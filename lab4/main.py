import numpy as np

def sigmoid(x):
    return 1/(1+np.exp(-x))

def sigmoid_d(x):
    s = sigmoid(x)
    return s*(1-s)
    # return np.exp(-x)/(1+np.exp(-x))**2

def relu(x):
    return np.maximum(0, x)

def relu_d(x):
    return np.where(x>0, 1, 0)

def leaky_relu(x, alpha=0.2):
    return np.where(x > 0, x, alpha * x)

def leaky_relu_d(x, alpha=0.2):
    return np.where(x > 0, 1.0, alpha)

# write a function for selecting distributions
def init_params(n_in, n_out, activation = "relu"):
    if activation == "relu":
        std = np.sqrt(2 / n_in)
        W = np.random.randn(n_in, n_out) * std
    elif activation in ("sigmoid", "tanh", "linear"):
        limit = np.sqrt(6/(n_in+n_out))
        W = np.random.uniform(-limit, limit, (n_in, n_out))
    b = np.zeros(n_out)
    return W, b

class Encoder():
    def __init__(self, input_size=784, hiden_size1=258, hiden_size2 =128, latent_size=64):
        self.input_size = input_size
        self.hiden_size1 = hiden_size1
        self.hiden_size2 = hiden_size2
        self.latent_size = latent_size
        self.W1, self.b1 = init_params(input_size, hiden_size1, activation="relu")
        self.W2, self.b2 = init_params(hiden_size1, hiden_size2, activation = "relu")
        self.W_mu, self.b_mu = init_params (hiden_size2,latent_size, activation="linear")
        self.W_logvar, self.b_logvar = init_params(hiden_size2, latent_size, activation="linear")

    def forward(self, x):
        self.x = x
        self.z1 = x @ self.W1 + self.b1
        self.h1 = relu(self.z1)

        self.z2 = self.h1 @ self.W2 + self.b2
        self.h2 = relu(self.z2)

        self.mu = self.h2 @ self.W_mu + self.b_mu
        self.logvar = self.h2 @ self.W_logvar + self.b_logvar

        self.eps = np.random.randn(*self.mu.shape)
        self.std = np.exp(0.5 * self.logvar)
        self.z = self.mu + self.std * self.eps

        return self.z, self.mu, self.logvar
    
    def backward(self, dz, beta=1.0):
        N = self.x.shape[0]

        # РЕПАМЕТРИЗАЦИЯ
        dmu = dz
        dstd = dz * self.eps
        dlogvar = dstd * 0.5 * self.std
        dmu_kl = self.mu / N
        dlogvar_kl = (np.exp(self.logvar) - 1) / (2 * N)

        dmu = dmu + beta * dmu_kl
        dlogvar = dlogvar + beta * dlogvar_kl

        dW_mu = self.h2.T @ dmu
        db_mu = np.sum(dmu, axis=0)
        dh_mu = dmu @ self.W_mu.T

        dW_logvar = self.h2.T @ dlogvar
        db_logvar = np.sum(dlogvar, axis=0)
        dh_logvar = dlogvar @ self.W_logvar.T

        dh2 = dh_mu + dh_logvar
        dz2 = dh2 * relu_d(self.z2)
        dW2 = self.h1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        dh1 = dz2 @ self.W2.T

        dz1 = dh1 * relu_d(self.z1)
        dW1 = self.x.T @ dz1
        db1 = np.sum(dz1, axis=0)

        return dW1, db1, dW2, db2, dW_mu, db_mu, dW_logvar, db_logvar
    
class Generator():
    def __init__(self, latent_size=64, hidden_size1=128,hidden_size2=256, output_size=784):
        self.latent_size = latent_size
        self.hidden_size1 = hidden_size1
        self.hidden_size2 = hidden_size2
        self.output_size = output_size

        self.W1, self.b1 = init_params(latent_size, hidden_size1, activation="relu")
        self.W2, self.b2 = init_params(hidden_size1, hidden_size2, activation="relu")
        self.W3, self.b3 = init_params(hidden_size2, output_size, activation="sigmoid")

    def forward(self, z):
        self.z = z
        self.a1 = z @ self.W1 + self.b1
        self.h1 = relu(self.a1)
        self.a2 = self.h1 @ self.W2 + self.b2
        self.h2 = relu(self.a2)

        self.a3 = self.h2 @ self.W3 + self.b3
        self.x_hat = sigmoid(self.a3)

        return self.x_hat
    
    def backward(self, dx_hat):
        da3 = dx_hat * sigmoid_d(self.a3)
        dW3 = self.h2.T @ da3
        db3 = np.sum(da3, axis=0)

        dh2 = da3 @ self.W3.T
        da2 = dh2 * relu_d(self.a2)
        dW2 = self.h1.T @ da2
        db2 = np.sum(da2, axis=0)

        dh1 = da2 @ self.W2.T
        da1 = dh1 * relu_d(self.a1)
        dW1 = self.z.T @ da1
        db1 = np.sum(da1, axis=0)

        dz = da1 @ self.W1.T

        return dz, dW1, db1, dW2, db2, dW3, db3
 

class Discriminator:
    def __init__(self, input_size=784, hidden_size1=256, hidden_size2=128):

        self.W1, self.b1 = init_params(input_size, hidden_size1, activation="relu")
        self.W2, self.b2 = init_params(hidden_size1, hidden_size2, activation="relu")
        self.W3, self.b3 = init_params(hidden_size2, 1, activation="sigmoid")

    def forward(self, x):
        self.x = x
        self.a1 = x @ self.W1 + self.b1
        self.h1 = leaky_relu(self.a1)
        self.a2 = self.h1 @ self.W2 + self.b2
        self.h2 = leaky_relu(self.a2)
        self.a3 = self.h2 @ self.W3 + self.b3
        self.output = sigmoid(self.a3)
        return self.output

    def backward(self, y):
        B = self.x.shape[0]
        da3 = (self.output - y) / B
        dW3 = self.h2.T @ da3
        db3 = np.sum(da3, axis=0)
        dh2 = da3 @ self.W3.T
        da2 = dh2 * leaky_relu_d(self.a2)
        dW2 = self.h1.T @ da2
        db2 = np.sum(da2, axis=0) 
        dh1 = da2 @ self.W2.T
        da1 = dh1 * leaky_relu_d(self.a1)
        dW1 = self.x.T @ da1
        db1 = np.sum(da1, axis=0)
        dx = da1 @ self.W1.T
        return dx, dW1, db1, dW2, db2, dW3, db3

