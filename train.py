import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Layer, Embedding, Dense, LayerNormalization, GlobalAveragePooling1D
import numpy as np
import pickle

# ================= DATA =================
def load_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()

text = load_data("hp_1.txt").lower()

tokenizer = Tokenizer(oov_token='<OOV>')
tokenizer.fit_on_texts([text])

total_words = len(tokenizer.word_index) + 1
tokens = tokenizer.texts_to_sequences([text])[0]

seq_len = 50
input_sequences = []

for i in range(seq_len, len(tokens)):
    input_sequences.append(tokens[i-seq_len:i+1])

input_sequences = np.array(
    pad_sequences(input_sequences, maxlen=seq_len+1, padding='pre')
)

X, y = input_sequences[:, :-1], input_sequences[:, -1]

# ================= ATTENTION =================
class MultiHeadAttention(Layer):
    def __init__(self, embed_dim, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.projection_dim = embed_dim // num_heads

        self.query_dense = Dense(embed_dim)
        self.key_dense = Dense(embed_dim)
        self.value_dense = Dense(embed_dim)
        self.combine_heads = Dense(embed_dim)

    def split_heads(self, x, batch_size):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.projection_dim))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def call(self, inputs):
        query, key, value = inputs
        batch_size = tf.shape(query)[0]

        query = self.split_heads(self.query_dense(query), batch_size)
        key = self.split_heads(self.key_dense(key), batch_size)
        value = self.split_heads(self.value_dense(value), batch_size)

        score = tf.matmul(query, key, transpose_b=True)
        score /= tf.math.sqrt(tf.cast(self.projection_dim, tf.float32))
        weights = tf.nn.softmax(score, axis=-1)

        attention = tf.matmul(weights, value)
        attention = tf.transpose(attention, perm=[0, 2, 1, 3])

        concat = tf.reshape(attention, (batch_size, -1, self.embed_dim))
        return self.combine_heads(concat)

# ================= TRANSFORMER =================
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
        attn_output = self.att([x, x, x])
        x = self.ln1(x + attn_output)
        ffn_output = self.ffn(x)
        return self.ln2(x + ffn_output)

# ================= EMBEDDING =================
class TokenAndPositionEmbedding(Layer):
    def __init__(self, maxlen, vocab_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.token = Embedding(vocab_size, embed_dim)
        self.pos = Embedding(maxlen, embed_dim)

    def call(self, x):
        positions = tf.range(0, tf.shape(x)[-1])
        return self.token(x) + self.pos(positions)

# ================= MODEL =================
embed_dim = 128
num_heads = 4
ff_dim = 512

inputs = tf.keras.Input(shape=(seq_len,))
x = TokenAndPositionEmbedding(seq_len, total_words, embed_dim)(inputs)
x = TransformerBlock(embed_dim, num_heads, ff_dim)(x)

# ✅ NO Lambda (important)
x = GlobalAveragePooling1D()(x)

outputs = Dense(total_words, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ================= TRAIN =================
model.fit(X, y, epochs=2, batch_size=64)

# ================= SAVE =================
model.save("model.h5")

with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)