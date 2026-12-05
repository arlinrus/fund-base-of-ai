import numpy as np
def binary_cross_entropy(Y, p, eps=1e-8):
    p = np.clip(p, eps, 1 - eps)
    L = -(Y * np.log(p) + (1 - Y) * np.log(1 - p))
    return np.mean(L)
