import numpy as np

def mse_loss(x, x_hat):
    return np.mean((x - x_hat)**2)

def mse_loss_d(x, x_hat):
    return 2 * (x_hat - x) / x.size

def kl(mu, logvar):
    kl = 0.5 * (mu ** 2 + np.exp(logvar) - 1 - logvar)
    return np.mean(np.sum(kl, axis=1))

def kl_d(mu, logvar):
    N = mu.shape[0]
    dmu = mu / N
    dlogvar = (np.exp(logvar) - 1) / (2*N)
    return dmu, dlogvar

def binary_cross_entropy(y, p):
    eps = 1e-12
    p = np.clip(p, eps, 1-eps)
    return -np.mean(y*np.log(p)+(1-y)*np.log(1-p))



