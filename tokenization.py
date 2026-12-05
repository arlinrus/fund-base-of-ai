from natasha import Segmenter, Doc
from collections import Counter
import numpy as np

class Tokenizator:
    def __init__(self, vocab_size=10000, max_len=64,method="word", n=3, bpe_merges=1000):

        self.segmenter = Segmenter()
        self.vocab = vocab_size
        self.max_len = max_len

        self.method = method
        self.n = n
        self.bpe_merges = bpe_merges
        self.merges = {}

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

    def merge_pair(self, tokens, pair):
        result = []
        i = 0

        while i < len(tokens):
            if i + 1 < len(tokens) and (tokens[i], tokens[i+1]) == pair:
                result.append(tokens[i] + tokens[i+1])
                i += 2
            else:
                result.append(tokens[i])
                i += 1

        return tuple(result)

    def fit_bpe(self, texts):
        word_counts = Counter()

        for text in texts:
            word_counts.update(self.split_words(text))

        words = Counter({
            tuple(word) + ("</w>",): freq
            for word, freq in word_counts.items()
        })

        alphabet = sorted({
            token
            for word in words
            for token in word
        })

        for token in alphabet:
            self.token_to_id[token] = len(self.token_to_id)

        for step in range(self.bpe_merges):

            if len(self.token_to_id) >= self.vocab:
                break

            pairs = Counter()

            for word, freq in words.items():
                for pair in zip(word, word[1:]):
                    pairs[pair] += freq

            if not pairs:
                break

            best_pair, freq = pairs.most_common(1)[0]

            if freq < 2:
                break

            self.merges[best_pair] = step

            merged = "".join(best_pair)

            if merged not in self.token_to_id:
                self.token_to_id[merged] = len(self.token_to_id)

            new_words = Counter()

            for word, freq in words.items():
                new_word = self.merge_pair(word, best_pair)
                new_words[new_word] += freq

            words = new_words

    def bpe(self, word):
        tokens = tuple(word) + ("</w>",)

        while len(tokens) > 1:

            pairs = [
                pair
                for pair in zip(tokens, tokens[1:])
                if pair in self.merges
            ]

            if not pairs:
                break

            best_pair = min(
                pairs,
                key=self.merges.__getitem__
            )

            tokens = self.merge_pair(tokens, best_pair)

        return list(tokens)

    def split_words(self, text):
        doc = Doc(text)
        doc.segment(self.segmenter)
        return [token.text for token in doc.tokens]
    
    def tokenizator(self, text):
        words = self.split_words(text)
        if self.method == "word":
            return words
        tokens = []
        for word in words:
            if self.method == "ngram":
                tokens.extend(self.ngrams(word))
            elif self.method == "bpe":
                tokens.extend(self.bpe(word))
        return tokens

    def fit(self, texts):
        self.token_to_id = {"<PAD>": 0, "<UNK>": 1}
        self.merges = {}

        if self.method == "bpe":
            self.fit_bpe(texts)

        else:
            counter = Counter()

            for text in texts:
                tokens = self.tokenizator(text)
                counter.update(tokens)

            for token, count in counter.most_common():

                if len(self.token_to_id) >= self.vocab:
                    break

                if token not in self.token_to_id:
                    self.token_to_id[token] = len(self.token_to_id)

        self.id_to_token = {
            idx: token
            for token, idx in self.token_to_id.items()
        }

        return self
    
    def encode(self, text):
        tokens = self.tokenizator(text)
        ids = [
            self.token_to_id.get(token, 1)
            for token in tokens
        ]
        ids = ids[:self.max_len]
        ids += [0] * (self.max_len - len(ids))
        return ids

    def decode(self, ids):
        return [
            self.id_to_token.get(idx, "<UNK>")
            for idx in ids
            if idx != 0]
    
    def transform(self, texts):
        encoded_texts = []
        for text in texts:
            ids = self.encode(text)
            encoded_texts.append(ids)
        X = np.array(encoded_texts, dtype=np.int64)
        return X
    
    def fit_transform(self, texts):
        self.fit(texts)
        encoded_text = self.transform(texts)
        return encoded_text




