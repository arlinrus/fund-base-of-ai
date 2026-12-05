# сначала импортировать все блоки 
import numpy as np 
import pandas as pd
from sklearn.model_selection import train_test_split
from tokenization import Tokenizator
from embedding import Embedding
from position_encoding import Positional_encoding
from multi_head_attention import MultiHeadSelfAttention
from addnorm import Add_Norm 
from feed_forward import FeedForward
from pooling import MaskedMeanPooling
from classifier import Classifier
from data_preprocessing import load_data, preprocess_data, split_data
from optimizator import AdamW
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score)

# ошибку такую буду использовать
def binary_cross_entropy(Y, p, eps=1e-8):
    p = np.clip(p, eps, 1 - eps)
    L = -(Y * np.log(p) + (1 - Y) * np.log(1 - p))
    return np.mean(L)

# гиперпараметры
max_len = 64
dmodel = 256
n_heads = 4
d_ff = 256
batch_size = 32
max_vocab = 10000
patience = 5

epochs = 20
lr = 0.0001
weight_decay = 0.001

def train(method = "word"):
    path = "/Users/arina/Desktop/university/ФОСИИ/russian_comments_from_2ch_pikabu.csv"
    data = load_data(path)
    data = preprocess_data(data)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(data)

    # необходимы вызвать токен 
    tokenizier = Tokenizator(vocab_size = max_vocab, max_len=max_len, method=method, n=3, bpe_merges=1000)
    X_train = tokenizier.fit_transform(X_train)
    X_test = tokenizier.transform(X_test)
    X_val = tokenizier.transform(X_val)

    vocab_size = len(tokenizier.token_to_id)
    embedding = Embedding(vocab_size=vocab_size, dmodel=dmodel)
    position_encoding = Positional_encoding(max_len = max_len, dmodel = dmodel)
    attention = MultiHeadSelfAttention(dmodel=dmodel, n_heads=n_heads)

    add_norm1 = Add_Norm(dmodel=dmodel)
    feed_forward = FeedForward(input=dmodel, output=dmodel, hidden=d_ff)
    add_norm2 = Add_Norm(dmodel=dmodel)

    pooling = MaskedMeanPooling()
    clasification = Classifier(dmodel=dmodel)

    # ВАЖНО! у оптимизатора weight_decay применяется только к матрице весов не к смещению b
    optimizer = AdamW(lr=lr, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=weight_decay) 
    params = {
    "embedding.W": embedding.W,

    "attention.W_Q": attention.W_Q,
    "attention.W_K": attention.W_K,
    "attention.W_V": attention.W_V,
    "attention.W_O": attention.W_O,

    "attention.b_Q": attention.b_Q,
    "attention.b_K": attention.b_K,
    "attention.b_V": attention.b_V,
    "attention.b_O": attention.b_O,

    "norm1.gamma": add_norm1.gamma,
    "norm1.beta": add_norm1.beta,

    "ffn.W1": feed_forward.W1,
    "ffn.b1": feed_forward.b1,
    "ffn.W2": feed_forward.W2,
    "ffn.b2": feed_forward.b2,

    "norm2.gamma": add_norm2.gamma,
    "norm2.beta": add_norm2.beta,

    "classifier.W": clasification.W,
    "classifier.b": clasification.b}

    def forward(X_batch):
        mask = X_batch != 0
        X_emb = embedding.forward(X_batch)
        X_pos = position_encoding.forward(X_emb)
        X_att = attention.forward(X_pos, mask)
        X_norm1 = add_norm1.forward(X_pos, X_att)
        X_ff = feed_forward.forward(X_norm1)
        X_norm2 = add_norm2.forward(X_norm1, X_ff)
        X_pool = pooling.forward(X_norm2, mask)
        p = clasification.forward(X_pool)

        return p

    def metrics(y_true, probabilities):
        y_true = y_true.ravel()
        y_pred = (probabilities.ravel() >= 0.5).astype(int)

        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0)
        }

    def evaluate(X, y):
        predictions = []
        total_loss = 0

        for i in range(0, len(X), batch_size):
            X_batch = X[i:i + batch_size]
            y_batch = y[i:i + batch_size].reshape(-1, 1)
            p = forward(X_batch)
            loss = binary_cross_entropy(y_batch, p)
            total_loss += loss * len(X_batch)
            predictions.append(p)

        predictions = np.concatenate(predictions, axis=0)
        return total_loss / len(X), metrics(y, predictions)
    best_loss = float("inf")
    counter = 0
    best_params = None
    best_epoch = 0
    N = X_train.shape[0]
    for epoch in range(epochs):
        indices = np.random.permutation(N)

        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]

        epoch_loss = 0
        train_predictions = []

        for i in range(0, N, batch_size):
            X_batch = X_shuffled[i:i + batch_size]
            y_batch = y_shuffled[i:i + batch_size].reshape(-1, 1)
            p = forward(X_batch)
            loss = binary_cross_entropy(y_batch, p)

            epoch_loss += loss * len(X_batch)
            train_predictions.append(p)

            dZ = (p - y_batch) / len(X_batch)
            d_pool = clasification.backward(dZ)
            d_norm2 = pooling.backward(d_pool)
            d_norm1_residual, d_ff_out = add_norm2.backward(d_norm2)
            d_norm1_ff = feed_forward.backward(d_ff_out)
            d_norm1 = d_norm1_residual + d_norm1_ff
            d_pos_residual, d_att = add_norm1.backward(d_norm1)
            d_pos_attention = attention.backward(d_att)
            d_pos = d_pos_residual + d_pos_attention
            d_emb = d_pos
            embedding.backward(d_emb)

            grad = {
                "embedding.W": embedding.dW,

                "attention.W_Q": attention.dW_Q,
                "attention.W_K": attention.dW_K,
                "attention.W_V": attention.dW_V,
                "attention.W_O": attention.dW_O,

                "attention.b_Q": attention.db_Q,
                "attention.b_K": attention.db_K,
                "attention.b_V": attention.db_V,
                "attention.b_O": attention.db_O,

                "norm1.gamma": add_norm1.dgamma,
                "norm1.beta": add_norm1.dbeta,

                "ffn.W1": feed_forward.dW1,
                "ffn.b1": feed_forward.db1,
                "ffn.W2": feed_forward.dW2,
                "ffn.b2": feed_forward.db2,

                "norm2.gamma": add_norm2.dgamma,
                "norm2.beta": add_norm2.dbeta,

                "classifier.W": clasification.dW,
                "classifier.b": clasification.db
            }

            optimizer.step(params, grad)
        train_loss = epoch_loss / N

        train_predictions = np.concatenate(train_predictions, axis=0)
        train_metrics = metrics(y_shuffled, train_predictions)
        val_loss, val_metrics = evaluate(X_val, y_val)
        if val_loss < best_loss:
            best_loss = val_loss
            counter = 0
            best_epoch = epoch + 1

            best_params = {
                name: W.copy()
                for name, W in params.items()
            }
        else:
            counter += 1
            if counter >= patience:
                print(f"Остановка на эпохе {epoch}: модель начала ухудшаться.")
            break

        print(f"\nEpoch {epoch + 1}/{epochs}")

        print(
            f"Train | Loss: {train_loss:.6f} | "
            f"Accuracy: {train_metrics['accuracy']:.4f} | "
            f"F1: {train_metrics['f1']:.4f}"
        )

        print(
            f"Val   | Loss: {val_loss:.6f} | "
            f"Accuracy: {val_metrics['accuracy']:.4f} | "
            f"F1: {val_metrics['f1']:.4f}"
        )

    # 7. TEST
    test_loss, test_metrics = evaluate(X_test, y_test)

    print("\nTEST RESULTS")
    print(f"Loss:      {test_loss:.6f}")
    print(f"Accuracy:  {test_metrics['accuracy']:.6f}")
    print(f"Precision: {test_metrics['precision']:.6f}")
    print(f"Recall:    {test_metrics['recall']:.6f}")
    print(f"F1-score:  {test_metrics['f1']:.6f}")


if __name__ == "__main__":
    train(method="ngram")



