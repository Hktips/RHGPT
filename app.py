import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Layer, Embedding, Dense, LayerNormalization

# ===== SAME CLASSES =====
class MultiHeadAttention(Layer):
    def __init__(self, embed_dim, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.projection_dim = embed_dim // num_heads

        self.q = Dense(embed_dim)
        self.k = Dense(embed_dim)
        self.v = Dense(embed_dim)
        self.combine = Dense(embed_dim)

    def split_heads(self, x, batch):
        x = tf.reshape(x, (batch, -1, self.num_heads, self.projection_dim))
        return tf.transpose(x, perm=[0,2,1,3])

    def call(self, inputs):
        q, k, v = inputs
        batch = tf.shape(q)[0]

        q = self.split_heads(self.q(q), batch)
        k = self.split_heads(self.k(k), batch)
        v = self.split_heads(self.v(v), batch)

        score = tf.matmul(q, k, transpose_b=True)
        score /= tf.math.sqrt(tf.cast(self.projection_dim, tf.float32))
        weights = tf.nn.softmax(score)

        attn = tf.matmul(weights, v)
        attn = tf.transpose(attn, perm=[0,2,1,3])

        concat = tf.reshape(attn, (batch, -1, self.embed_dim))
        return self.combine(concat)

class TransformerBlock(Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, **kwargs):
        super().__init__(**kwargs)
        self.att = MultiHeadAttention(embed_dim, num_heads)
        self.ffn = tf.keras.Sequential([
            Dense(ff_dim, activation="relu"),
            Dense(embed_dim)
        ])
        self.ln1 = LayerNormalization()
        self.ln2 = LayerNormalization()

    def call(self, x):
        x = self.ln1(x + self.att([x, x, x]))
        return self.ln2(x + self.ffn(x))

class TokenAndPositionEmbedding(Layer):
    def __init__(self, maxlen, vocab_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.token = Embedding(vocab_size, embed_dim)
        self.pos = Embedding(maxlen, embed_dim)

    def call(self, x):
        positions = tf.range(0, tf.shape(x)[-1])
        return self.token(x) + self.pos(positions)

# ===== LOAD MODEL =====
model = tf.keras.models.load_model(
    "model.h5",
    custom_objects={
        "MultiHeadAttention": MultiHeadAttention,
        "TransformerBlock": TransformerBlock,
        "TokenAndPositionEmbedding": TokenAndPositionEmbedding
    }
)

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

seq_len = 50

# ===== GENERATE =====
def generate_text(seed_text, next_words=20):
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=seq_len, padding='pre')

        pred = model.predict(token_list, verbose=0)
        index = np.argmax(pred)

        for word, i in tokenizer.word_index.items():
            if i == index:
                seed_text += " " + word
                break

    return seed_text

# ===== UI =====
st.title("🤖 Transformer Text Generator")

text = st.text_input("Enter text:", "harry potter")

if st.button("Generate"):
    st.write(generate_text(text))