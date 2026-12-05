import numpy as np

class Positional_encoding():
    def __init__(self, max_len, dmodel):
        self.max_len = max_len
        self.dmodel = dmodel
        self.PE = np.zeros((max_len, dmodel))
        for pos in range(max_len):
            for i in range(0, dmodel, 2):
                self.PE[pos, i] = np.sin(pos / (10000 ** (i / dmodel))) #четный индекс столбца
                if i + 1 < dmodel:
                    self.PE[pos, i + 1] = np.cos(pos / (10000 ** (i / dmodel))) # нечетный индекс столбца

    def forward(self, X):
        B, L, D = X.shape
        Y = np.zeros_like(X)
        for b in range(B):
            for l in range(L):
                for d in range(D):
                    Y[b, l, d] = X[b, l, d] + self.PE[l, d]

        # L = X.shape[1]
        # Y = X + self.PE[:L, :]
        return Y 

    def backward(self, grad_output):
        return grad_output
        
