import numpy as np
from embedding import glorot
def relu(x):
    return np.maximum(0, x)

def relu_d(x):
    return (x > 0 ).astype(float)

def gelu(X):
    return 0.5 * X * (1 + np.tanh(np.sqrt(2 / np.pi) * (X + 0.044715 * X**3)))

def gelu_d(X):
    u = np.sqrt(2 / np.pi) * (X + 0.044715 * X**3)
    du = np.sqrt(2 / np.pi) * (1 + 3 * 0.044715 * X**2)
    return 0.5 * (1 + np.tanh(u)) + \
           0.5 * X * (1 - np.tanh(u)**2) * du

class FeedForward:
    def __init__(self, input, output, hidden):
        self.input = input
        self.output = output
        self.hidden = hidden
        self.W1, self.b1 = glorot(input, hidden)
        self.W2, self.b2 = glorot(hidden, output)

    def forward(self, X):
        self.X = X
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = gelu(self.Z1)
        Z2 = self.A1 @ self.W2 + self.b2
        return Z2

    def backward(self, grad_output):
        self.dW2 = self.A1.reshape(-1, self.hidden).T @ grad_output.reshape(-1, self.output)
        self.db2 = grad_output.sum(axis=(0,1))
        dA1 = grad_output @ self.W2.T
        dZ1 = dA1 * gelu_d(self.Z1)
        self.dW1 = (self.X.reshape(-1, self.input).T @ dZ1.reshape(-1, self.hidden))
        self.db1 = dZ1.sum(axis=(0,1))
        dX = dZ1 @ self.W1.T
        return dX