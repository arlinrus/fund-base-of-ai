import numpy as np
# add norm используется 2 раза
class Add_Norm:
    def __init__(self, dmodel, eps=1e-8):
        self.dmodel = dmodel 
        self.gamma = np.ones(dmodel) 
        self.beta = np.zeros(dmodel)
        self.eps = eps

    def forward(self, X, Y):
        R = X + Y # сохранять исходную информацию о токенах и облегчает распространение градиентов при обучении
        mu = (1 / self.dmodel) * np.sum(R, axis=2, keepdims=True)
        sigma_2 = (1 / self.dmodel) * np.sum((R - mu)**2, axis=2, keepdims=True)
        R_ = (R-mu)/(np.sqrt(sigma_2 + self.eps))
        Z = self.gamma * R_ + self.beta
        self.R_ = R_
        self.sigma_2 = sigma_2
        self.R_centered = R - mu
        return Z

    def backward(self, grad_output):
        self.dgamma = np.sum(grad_output * self.R_, axis=(0,1))
        self.dbeta = grad_output.sum(axis=(0, 1))
        dR_ = grad_output * self.gamma
        std = np.sqrt(self.sigma_2 + self.eps)
        dR_direct = dR_ / std
        dsigma_2 = np.sum(dR_ * self.R_centered * (-0.5) * (self.sigma_2 + self.eps)**(-1.5), axis=2, keepdims=True)
        dR_var = dsigma_2 * (2 * self.R_centered / self.dmodel)
        dmu = -np.sum(dR_direct + dR_var, axis=2, keepdims=True)
        dR_mean = dmu / self.dmodel
        dR = dR_direct + dR_var + dR_mean
        dX = dR
        dY = dR
        return dX, dY

    



        

        








