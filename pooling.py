import numpy as np

class MaskedMeanPooling:
    def __init__(self, eps=1e-8):
        self.eps = eps

    def forward(self, X, mask):
        self.mask = mask[:, :, None]
        self.count = np.sum(self.mask, axis=1)
        self.count = np.maximum(self.count, self.eps)
        P = np.sum(X * self.mask, axis=1) / self.count
        return P
    def backward(self, grad_output):
        grad_output = grad_output[:, None, :]
        count = self.count[:, :, None]
        dX = grad_output * self.mask / count
        return dX
