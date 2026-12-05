import numpy as np
from embedding import glorot

class Classifier:
    def __init__(self, dmodel):
        self.W, self.b = glorot(dmodel, 1)

    def sigmoid(self, X):
        X = np.clip(X, -500, 500)
        return 1 / (1 + np.exp(-X))

    def forward(self, X):
        self.X = X
        self.Z = X @ self.W + self.b
        self.Y_pred = self.sigmoid(self.Z)
        return self.Y_pred

    def backward(self, grad_output):
        self.dW = self.X.T @ grad_output
        self.db = np.sum(grad_output, axis=0)
        dX = grad_output @ self.W.T
        return dX