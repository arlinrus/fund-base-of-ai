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

class Rotation_encoding:
    def __init__(self, max_len, dk):
        self.max_len = max_len
        self.dk = dk
        positions = np.arange(max_len)
        i = np.arange(0, dk, 2)
        angles = positions[:, None] / (10000 ** (i / dk))
        self.cos = np.cos(angles)
        self.sin = np.sin(angles)

    def forward(self, X):
        B, H, L, D = X.shape
        cos = self.cos[:L]
        sin = self.sin[:L]
        X_even = X[..., 0::2]
        X_odd = X[..., 1::2]
        Y = np.zeros_like(X)
        Y[..., 0::2] = X_even * cos - X_odd * sin
        Y[..., 1::2] = X_even * sin + X_odd * cos
        return Y

    def backward(self, grad_output):
        B, H, L, D = grad_output.shape
        cos = self.cos[:L]
        sin = self.sin[:L]
        grad_even = grad_output[..., 0::2]
        grad_odd = grad_output[..., 1::2]
        dX = np.zeros_like(grad_output)
        dX[..., 0::2] = grad_even * cos + grad_odd * sin
        dX[..., 1::2] = -grad_even * sin + grad_odd * cos

        return dX
        
