import numpy as np

class SGD():
    def __init__(self, lr = 0.01):
        self.lr = lr

    def step(self, params, grads):
        for param, grad in zip(params, grads):
            param -= self.lr * grad

class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):

        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

        self.m = None
        self.v = None
        self.t = 0
    def step(self, params, grads):

        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        for i, (param, grad) in enumerate(zip(params, grads)):

            # 1 m
            self.m[i] = (self.beta1 * self.m[i]+ (1 - self.beta1) * grad)

            # 2 m
            self.v[i] = (self.beta2 * self.v[i] + (1 - self.beta2) * grad**2)

            # Коррекция смещения
            m_hat = self.m[i] / (1 - self.beta1**self.t)
            v_hat = self.v[i] / (1 - self.beta2**self.t)

            # Обновление параметра
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)