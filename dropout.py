import numpy as np

class Dropout:
    def __init__(self, p=0.1):
        self.p = p
        self.mask = None

    def forward(self, X, training=True):
        if not training:
            self.mask = None
            return X
        self.mask = (np.random.rand(*X.shape) >= self.p).astype(X.dtype)
        Y = X * self.mask / (1 - self.p)
        return Y

    def backward(self, grad_output):
        if self.mask is None:
            return grad_output
        dX = grad_output * self.mask / (1 - self.p)
        return dX
