import numpy as np

def glorot(rng, n_in, n_out): # инициализация начальных весов
    limit = np.sqrt(6.0 / (n_in + n_out))
    return rng.uniform(-limit, limit, size=(n_in, n_out))


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))

class RecurentRegressor:
    name = 'base'
    def __init__(self, input_dim, hidden_dim, seed = 0):
        self.D = input_dim
        self.H = hidden_dim
        self.rng = np.random.default_rng(seed)
        self.params = {}
        self.grads = {}
        self._init_cell() 
        self.params["Wo"] = glorot(self.rng, self.H, 1)
        self.params["bo"] = np.zeros(1)
        self._cache = None

    def _init_cell(self):
        raise NotImplementedError

    def _cell_forward(self, X):
        raise NotImplementedError

    def _cell_backward(self, dh_last, cache):
        raise NotImplementedError

    def forward(self, X):
        h_last, cell_cache = self._cell_forward(X)
        y_hat = (h_last @ self.params["Wo"] + self.params["bo"])[:, 0]
        self._cache = (h_last, cell_cache)
        return y_hat

    def backward(self, dy):
        h_last, cell_cache = self._cache
        dy = dy[:, None]
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.grads["Wo"] = h_last.T @ dy
        self.grads["bo"] = dy.sum(axis=0)
        dh_last = dy @ self.params["Wo"].T
        self._cell_backward(dh_last, cell_cache)

    def predict(self, X, batch_size=2048):
        out = []
        for i in range(0, len(X), batch_size):
            out.append(self.forward(X[i:i + batch_size]))
        return np.concatenate(out)

    def n_params(self):
        return int(sum(v.size for v in self.params.values()))

    
# h_t = tanh(x_t Wx + h_{t-1} Wh + b)
class RNN(RecurentRegressor):
    name = 'RNN'

    def _init_cell(self):
        p = self.params
        p["Wx"] = glorot(self.rng, self.D, self.H)
        p["Wh"] = glorot(self.rng, self.H, self.H)
        p["b"] = np.zeros(self.H)


    def _cell_forward(self, X):
        p = self.params
        N, T, _ = X.shape
        h = np.zeros((N, self.H))
        hs = [h]
        for t in range(T):
            h = np.tanh(X[:,t]@p["Wx"] + h@p["Wh"] + p["b"])
            hs.append(h)
        return h, (X,hs)

    def _cell_backward(self, dh_last, cache):
        p, g = self.params, self.grads
        X, hs = cache
        dh = dh_last
        for t in reversed(range(X.shape[1])):
            da = dh * (1-hs[t+1]**2)
            g["Wx"] += X[:, t].T @ da
            g["Wh"] += hs[t].T @ da
            g["b"] += da.sum(axis=0)
            dh = da @ p["Wh"].T


class LSTM(RecurentRegressor):
    name = 'LSTM' 

    def _init_cell(self):
        D, H, rng = self.D, self.H, self.rng
        Wx_i = glorot(rng, D, H) # для гейта входа i 
        Wx_f = glorot(rng, D, H) # для гейта забывания f 
        Wx_o = glorot(rng, D, H) # для гейта выхода o 
        Wx_g = glorot(rng, D, H) # для  g 
        
        # рекуррентные веса (память -> память), размер (H, H) 
        Wh_i = glorot(rng, H, H) 
        Wh_f = glorot(rng, H, H) 
        Wh_o = glorot(rng, H, H) 
        Wh_g = glorot(rng, H, H) # смещения, размер (H,) 

        b_i = np.zeros(H) 
        b_f = np.ones(H) # чтобы сохранить большую часть старой памяти 
        b_o = np.zeros(H) 
        b_g = np.zeros(H)

        self.params["Wx"] = np.hstack([Wx_i, Wx_f, Wx_o, Wx_g])
        self.params["Wh"] = np.hstack([Wh_i, Wh_f,Wh_o, Wh_g])
        self.params["b"] = np.concatenate([b_i, b_f, b_o, b_g])  

    def _cell_forward(self, X):
        p, H = self.params, self.H
        N, T, _ = X.shape
        h = np.zeros((N, H))
        c = np.zeros((N, H))
        steps = []
        for t in range(T):
            x = X[:, t]
            a = x @ p["Wx"] + h @ p["Wh"] + p["b"] 
            i = sigmoid(a[:, 0 * H:1 * H]) # сколько записать 
            f = sigmoid(a[:, 1 * H:2  * H]) # сколько оставить 
            o = sigmoid(a[:, 2 * H:3 * H]) # сколько показать 
            g = np.tanh(a[:, 3 * H:4 * H]) # что записать
            c_new = f*c + i*g 
            tc = np.tanh(c_new) 
            h_new = o * tc 
            steps.append((x, h, c, i, f, o, g, tc))
            h, c = h_new, c_new
        return h, steps

    def _cell_backward(self, dh_last, cache):
        p, grads = self.params, self.grads  
        dh = dh_last
        dc = np.zeros_like(dh_last)
        for x, h_prev, c_prev, i, f, o, g, tc in reversed(cache):
            # h=o*tanh(c)
            do = dh * tc # к выходному гейту
            dc = dc + dh * o * (1- tc ** 2) #к состоянию памяти
            #c = f * c_prev + i * g
            di = dc * g  
            dg = dc * i
            df = dc * c_prev
            dc = dc * f
            da = np.hstack([di * i * (1 - i),
                            df * f * (1 - f),
                            do * o * (1 - o),
                            dg * (1 - g ** 2)])
            grads["Wx"] += x.T @ da
            grads["Wh"] += h_prev.T @ da
            grads["b"] += da.sum(axis=0)
            dh = da @ p["Wh"].T



class GRU(RecurentRegressor):
        name = 'GRU'  
        
        def _init_cell(self):
            D, H, rng = self.D, self.H, self.rng

            # входные веса (D, H): для z, r, n
            Wx_z = glorot(rng, D, H)
            Wx_r = glorot(rng, D, H)
            Wx_n = glorot(rng, D, H)

            # рекуррентные веса (H, H)
            Wh_z = glorot(rng, H, H)
            Wh_r = glorot(rng, H, H)
            Wh_n = glorot(rng, H, H)

            b_z = np.zeros(H)
            b_r = np.zeros(H)
            b_n = np.zeros(H)

            self.params["Wx"] = np.hstack([Wx_z, Wx_r, Wx_n])          # (D, 3H)
            self.params["Wh"] = np.hstack([Wh_z, Wh_r, Wh_n])          # (H, 3H)
            self.params["b"] = np.concatenate([b_z, b_r, b_n])         # (3H,)

        def _cell_forward(self, X):
            p, H = self.params, self.H
            N, T, _ = X.shape
            h = np.zeros((N, H))  
            steps = []
            for t in range(T):
                x = X[:, t]
                ax = x @ p["Wx"] + p["b"] # вклад в блоки 
                ah = h @ p["Wh"][:, :2 * H]# скрытое состояние только на два гейта
                z = sigmoid(ax[:, 0:H] + ah[:, 0:H]) # регулировка внимания предыдущего скрытого состояния на кандидата h
                r = sigmoid(ax[:, H:2 * H] + ah[:, H:2 * H]) #регулировка предыдуш. скрытого состояния при вычислении нового кандидата
                n = np.tanh(ax[:, 2*H:3*H] + (r * h) @ p["Wh"][:, 2*H:3*H]) 
                # использую z для обновления скрытого состояния
                h_new = (1-z) * h + z*n
                steps.append((x, h , z, r, n))
                h = h_new
            return h, steps

        def _cell_backward(self, dh_last, cache):
            p, grads, H = self.params, self.grads, self.H
            Wh_zr = p["Wh"][:, :2 * H]
            Wh_n = p["Wh"][:, 2*H:3*H]  
            dh = dh_last
            for x, h_prev, z, r, n, in reversed(cache):
            # h=1-z * h_prev + z * n передаем через reset gate
                dn = dh * z 
                dz = dh * (n-h_prev)
                dh_prev = dh * (1-z)

                # n = tanh(x*wx_n+(r*h*prev)whn+bn)
                da_n = dn *(1-n**2)
                grads["Wx"][:, 2 * H:] += x.T @ da_n 
                grads["Wh"][:, 2 * H:] += (r * h_prev).T @ da_n  
                grads["b"][2 * H:] += da_n.sum(axis=0) 
                drh = da_n @ Wh_n.T
                dr = drh * h_prev
                dh_prev += drh * r

                # градиент через сигмоиду
                da_zr = np.hstack([dz * z * (1-z), dr * r * (1-r)])
                grads["Wx"][:, :2 * H] += x.T @ da_zr
                grads["Wh"][:, :2*H] += h_prev.T @ da_zr
                grads["b"][:2*H] += da_zr.sum(axis=0)
                dh_prev += da_zr @ Wh_zr.T
                dh = dh_prev


