import numpy as np

def glorot(n_in, n_out):
    limit = np.sqrt(6 / (n_in + n_out))
    W = np.random.uniform(-limit, limit,(n_in,n_out))
    b = np.zeros(n_out)
    return W, b

class Embedding:
    def __init__(self, vocab_size, dmodel):
        self.vocab_size = vocab_size
        self.dmode = dmodel
        self.W, _ = glorot(vocab_size, dmodel)
        self.W[0] = 0

    def forward(self, X):
        self.X = X
        Y = self.W[X]
        return Y

    def backward(self, grad_output):
        self.dW = np.zeros_like(self.W)
        B, L = self.X.shape
        #разбить на количество комментариев в батче
        for i in range(B):
            # количество позиций токенов в комментарии          
            for j in range(L):
                token_id = self.X[i, j]
                grad = grad_output[i, j]
                self.dW[token_id] += grad
        self.dW[0] = 0


