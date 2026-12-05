import numpy as np

class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

        self.m = {}
        self.v = {}
        self.t = 0

    def step(self, params, grad):
        self.t += 1

        for name in params:
            W = params[name]
            g = grad[name]

            if name not in self.m:
                self.m[name] = np.zeros_like(W)
                self.v[name] = np.zeros_like(W)

            self.m[name] = (self.beta1 * self.m[name] + (1 - self.beta1) * g)
            self.v[name] = (self.beta2 * self.v[name]+ (1 - self.beta2) * g**2)
            m_hat = self.m[name] / (1 - self.beta1**self.t)
            v_hat = self.v[name] / (1 - self.beta2**self.t)
            W -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

class AdamW:
    def __init__(self, lr=0.001, beta1=0.9,
                 beta2=0.999, eps=1e-8, weight_decay=0.01):

        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay

        self.m = {}
        self.v = {}
        self.t = 0

    def step(self, params, grad):
        self.t += 1

        for name in params:
            W = params[name]
            g = grad[name]

            if name not in self.m:
                self.m[name] = np.zeros_like(W)
                self.v[name] = np.zeros_like(W)

            self.m[name] = (
                self.beta1 * self.m[name] +
                (1 - self.beta1) * g
            )

            self.v[name] = (
                self.beta2 * self.v[name] +
                (1 - self.beta2) * g**2
            )

            m_hat = self.m[name] / (1 - self.beta1**self.t)
            v_hat = self.v[name] / (1 - self.beta2**self.t)

            # Weight Decay только для матриц весов
            if W.ndim >= 2:
                W -= self.lr * self.weight_decay * W

            # Обновление параметров
            W -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)



                    



