import numpy as np
from embedding import glorot

class MultiHeadSelfAttention:
    def __init__(self, dmodel, n_heads):
        self.dmodel = dmodel
        self.n_heads = n_heads
        self.dk = dmodel // n_heads
        self.W_Q, self.b_Q = glorot(dmodel, dmodel)
        self.W_K, self.b_K = glorot(dmodel, dmodel)
        self.W_V, self.b_V = glorot(dmodel, dmodel)
        self.W_O, self.b_O = glorot(dmodel, dmodel)

    def split_heads(self, X):
        B, L, D = X.shape
        X = X.reshape(B, L, self.n_heads, self.dk)
        return X.transpose(0, 2, 1, 3)

    def combine_heads(self, X):
        B, H, L, D = X.shape
        X = X.transpose(0, 2, 1, 3)
        return X.reshape(B, L, self.dmodel)

    def softmax(self, scores, mask=None):
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        max_scores = np.max(scores, axis=-1, keepdims=True)
        max_scores = np.where(np.isfinite(max_scores), max_scores, 0.0)
        exp_scores = np.exp(scores - max_scores)
        sums = exp_scores.sum(axis =- 1, keepdims = True)
        return np.divide(exp_scores, sums, out=np.zeros_like(exp_scores), where=sums > 0)

    def forward(self, X, mask=None):
        self.X = X
        Q = X @ self.W_Q + self.b_Q
        K = X @ self.W_K + self.b_K
        V = X @ self.W_V + self.b_V

        # split for heads
        self.Q = self.split_heads(Q)
        self.K = self.split_heads(K)
        self.V = self.split_heads(V)
        
        scores = (self.Q @ self.K.swapaxes(-1,-2)/ np.sqrt(self.dk))
        if mask is not None:
            mask = mask[:, None, :]
        self.A = self.softmax(scores, max)
        heads = self.A @ self.V
        self.H = self.combine_heads(heads)
        Y = Y = self.H @ self.W_O + self.b_O
        return Y

    def backward(self, grad_output):
        self.dW_O = (
            self.H.reshape(-1, self.dmodel).T
            @ grad_output.reshape(-1, self.dmodel)
        )
        self.db_O = grad_output.sum(axis=(0, 1))
        dH = grad_output @ self.W_O.T
        dHeads = self.split_heads(dH)
        dA = dHeads @ self.V.swapaxes(-1, -2)
        dV = self.A.swapaxes(-1, -2) @ dHeads
        dS = self.A * (dA - np.sum(dA * self.A, axis=-1, keepdims=True))

        dQ = (dS @ self.K) / np.sqrt(self.dk)
        dK = (dS.swapaxes(-1, -2) @ self.Q) / np.sqrt(self.dk)

        dQ = self.combine_heads(dQ)
        dK = self.combine_heads(dK)
        dV = self.combine_heads(dV)

        X_flat = self.X.reshape(-1, self.dmodel)

        self.dW_Q = X_flat.T @ dQ.reshape(-1, self.dmodel)
        self.dW_K = X_flat.T @ dK.reshape(-1, self.dmodel)
        self.dW_V = X_flat.T @ dV.reshape(-1, self.dmodel)

        self.db_Q = dQ.sum(axis=(0, 1))
        self.db_K = dK.sum(axis=(0, 1))
        self.db_V = dV.sum(axis=(0, 1))

        dX = (
            dQ @ self.W_Q.T
            + dK @ self.W_K.T
            + dV @ self.W_V.T
        )

        return dX


mha = MultiHeadSelfAttention(
    dmodel=128,
    n_heads=4
)

X = np.random.randn(32, 64, 128)

mask = np.ones((32, 64), dtype=bool)
mask[:, -10:] = False

Y = mha.forward(X, mask)

grad_output = np.random.randn(*Y.shape)

dX = mha.backward(grad_output)

print("Input:", X.shape)
print("Q:", mha.Q.shape)
print("K:", mha.K.shape)
print("V:", mha.V.shape)
print("Attention:", mha.A.shape)
print("Output:", Y.shape)
print("dX:", dX.shape)


            