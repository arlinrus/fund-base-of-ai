from natasha import Segmenter, Doc
from collections import Counter
import numpy as np


class Tokenizator:
    def __init__(self, vocab_size=10000, max_len=64, n=3):
        self.segmenter = Segmenter()
        self.vocab = vocab_size
        self.max_len = max_len
        self.n = n
        self.token_to_id = {"<PAD>": 0, "<UNK>": 1}
        self.id_to_token = {0: "<PAD>", 1: "<UNK>"}

    def ngrams(self, word):
        if not any(char.isalpha() for char in word):
            return [word]
        word = "." + word + "."
        if len(word) < self.n:
            return [word]
        tokens = []
        for i in range(len(word) - self.n + 1):
            tokens.append(word[i:i + self.n])
        return tokens

    def split_words(self, text):
        doc = Doc(text)
        doc.segment(self.segmenter)
        return [token.text for token in doc.tokens]

    def tokenizator(self, text):
        words = self.split_words(text)
        tokens = []
        for word in words:
            tokens.extend(self.ngrams(word))
        return tokens

    def fit(self, texts):
        self.token_to_id = {"<PAD>": 0, "<UNK>": 1}
        counter = Counter()
        for text in texts:
            tokens = self.tokenizator(text)
            counter.update(tokens)
        for token, _ in counter.most_common():
            if len(self.token_to_id) >= self.vocab:
                break
            if token not in self.token_to_id:
                self.token_to_id[token] = len(self.token_to_id)
        self.id_to_token = {
            idx: token
            for token, idx in self.token_to_id.items()}
        return self

    def encode(self, text):
        tokens = self.tokenizator(text)
        ids = [
            self.token_to_id.get(token, 1)
            for token in tokens]
        ids = ids[:self.max_len]
        ids += [0] * (self.max_len - len(ids))
        return ids

    # def decode(self, ids): # требуется для откладки
    #     return [
    #         self.id_to_token.get(idx, "<UNK>")
    #         for idx in ids
    #         if idx != 0]

    def transform(self, texts):
        encoded_texts = []
        for text in texts:
            ids = self.encode(text)
            encoded_texts.append(ids)
        X = np.array(encoded_texts, dtype=np.int64)
        return X

    def fit_transform(self, texts):
        self.fit(texts)
        return self.transform(texts)