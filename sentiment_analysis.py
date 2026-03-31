import pandas as pd
import re
import numpy as np

columns = ["target", "id", "date", "flag", "username", "comment"]

df = pd.read_csv(
    "twitter,csv.csv",        
    encoding="latin-1",
    header=None,
    names=columns,
    on_bad_lines="skip"
)

print("First few rows:")
print(df.head())
print("Columns:", df.columns)

df = df.drop(columns=["id", "date", "flag", "username"])

print("Missing values per column:")
print(df.isnull().sum())

df = df.dropna()  

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"@[A-Za-z0-9_]+", "", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text.strip()

df["clean_text"] = df["comment"].apply(clean_text)

label_map = {0: 0, 2: 1, 4: 2}
df["target"] = df["target"].map(label_map)

df = df.dropna()  

texts = df["clean_text"].tolist()
labels = df["target"].astype(int).tolist()

def build_vocab(texts):
    vocab = {}
    for text in texts:
        for word in text.split():
            if word not in vocab:
                vocab[word] = len(vocab) + 1
    return vocab

def texts_to_sequences(texts, vocab):
    return [[vocab.get(word, 0) for word in text.split()] for text in texts]

def pad_sequences(sequences, max_len):
    padded = np.zeros((len(sequences), max_len), dtype=np.int32)
    for i, seq in enumerate(sequences):
        trunc = seq[:max_len]
        padded[i, :len(trunc)] = trunc
    return padded

vocab = build_vocab(texts)
sequences = texts_to_sequences(texts, vocab)

max_length = 100
X = pad_sequences(sequences, max_length)
Y = np.array(labels)

def train_test_split(X, Y, test_ratio=0.2):
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    split = int(len(X) * (1 - test_ratio))
    return X[indices[:split]], X[indices[split:]], Y[indices[:split]], Y[indices[split:]]

X_train, X_test, y_train, y_test = train_test_split(X, Y)


vocab_size = len(vocab) + 1
embedding_dim = 50
hidden_dim = 64
output_dim = 3
learning_rate = 0.005

def init_weights(shape):
    return np.random.randn(*shape) * 0.01

E = init_weights((vocab_size, embedding_dim))
W_x = init_weights((hidden_dim, embedding_dim))
W_h = init_weights((hidden_dim, hidden_dim))
b_h = np.zeros(hidden_dim)

W_out = init_weights((output_dim, hidden_dim))
b_out = np.zeros(output_dim)

def tanh(x):
    return np.tanh(x)

def dtanh(x):
    return 1 - np.tanh(x) ** 2

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def forward(x):
    h_prev = np.zeros(hidden_dim)
    hidden_states = []

    for idx in x:
        x_t = E[idx] if idx != 0 else np.zeros(embedding_dim)
        h_t = tanh(W_x @ x_t + W_h @ h_prev + b_h)
        hidden_states.append(h_t)
        h_prev = h_t

    logits = W_out @ h_prev + b_out
    probs = softmax(logits)
    return probs, hidden_states

def cross_entropy_loss(probs, target):
    return -np.log(probs[target] + 1e-10)

num_epochs = 2

for epoch in range(num_epochs):
    total_loss = 0

    for i in range(len(X_train)):
        x = X_train[i]
        target = y_train[i]

        probs, hidden_states = forward(x)
        loss = cross_entropy_loss(probs, target)
        total_loss += loss

        d_logits = probs.copy()
        d_logits[target] -= 1

        grad_W_out = np.outer(d_logits, hidden_states[-1])
        grad_b_out = d_logits

        d_h = W_out.T @ d_logits
        d_pre = d_h * dtanh(hidden_states[-1])

        W_out -= learning_rate * grad_W_out
        b_out -= learning_rate * grad_b_out
        b_h   -= learning_rate * d_pre

    print(f"Epoch {epoch+1}/{num_epochs}, Avg Loss: {total_loss/len(X_train):.4f}")

def predict(x):
    probs, _ = forward(x)
    return np.argmax(probs)

accuracy = np.mean([predict(X_test[i]) == y_test[i] for i in range(len(X_test))])
print(f"Test Accuracy: {accuracy * 100:.2f}%")

def predict_sentiment(sentence):
    sentence = clean_text(sentence)
    seq = [vocab.get(word, 0) for word in sentence.split()]
    padded = pad_sequences([seq], max_length)
    sentiment_map = {0: "negative", 1: "neutral", 2: "positive"}
    return sentiment_map[predict(padded[0])]

new_tweets = [
    "I absolutely love this!",
    "I'm not really enjoying the movie."
]

for tweet in new_tweets:
    print(f"Tweet: {tweet}")
    print("Predicted Sentiment:", predict_sentiment(tweet))
    print()
