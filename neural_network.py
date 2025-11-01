
import numpy as np
import matplotlib.pyplot as plt

def bipolar_step(u):
    return 1 if u >= 0 else -1

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def dsigmoid(y):
    return y * (1.0 - y)

def tanh(x):
    return np.tanh(x)

def dtanh(y):
    return 1.0 - y**2


class Perceptron:
    def __init__(self, X_train, y_train, learning_rate=1e-3, max_epoch=1000, plot=True):
        self.p, self.N = X_train.shape
        self.X_train = np.vstack((-np.ones((1, self.N)), X_train))
        self.d = y_train.reshape(-1, 1)
        self.lr = learning_rate
        self.max_epoch = max_epoch
        self.w = np.random.random_sample((self.p + 1, 1)) - .5
        self.plot = plot
        if plot and self.p == 2:
            self.fig = plt.figure(1)
            self.ax = self.fig.add_subplot()
            self.ax.scatter(self.X_train[1, self.d[:, 0] == 1], self.X_train[2, self.d[:, 0] == 1], marker='s', s=120)
            self.ax.scatter(self.X_train[1, self.d[:, 0] == -1], self.X_train[2, self.d[:, 0] == -1], marker='o', s=120)
            self.ax.set_xlim(np.min(self.X_train[1])-1, np.max(self.X_train[1])+1)
            self.ax.set_ylim(np.min(self.X_train[2])-1, np.max(self.X_train[2])+1)
            self.x1 = np.linspace(self.ax.get_xlim()[0]-1, self.ax.get_xlim()[1]+1)
            self.draw_line()

    def draw_line(self, c='k', alpha=1, lw=2):
        if self.p != 2:
            return
        if np.isclose(self.w[2, 0], 0.0):
            return
        x2 = -self.w[1, 0] / self.w[2, 0] * self.x1 + self.w[0, 0] / self.w[2, 0]
        x2 = np.nan_to_num(x2)
        plt.plot(self.x1, x2, c=c, alpha=alpha, lw=lw)

    def activation_function(self, u):
        return 1 if u >= 0 else -1

    def fit(self):
        epochs = 0
        for _ in range(self.max_epoch):
            error_flag = False
            for k in range(self.N):
                x_k = self.X_train[:, k].reshape(self.p + 1, 1)
                u_k = (self.w.T @ x_k)[0, 0]
                y_k = self.activation_function(u_k)
                d_k = self.d[k, 0]
                e_k = d_k - y_k
                if e_k != 0:
                    error_flag = True
                self.w = self.w + self.lr * e_k * x_k

            if self.plot and self.p == 2:
                plt.pause(.1)
                self.draw_line(c='r', alpha=.4)
            epochs += 1
            if not error_flag:
                break

        if self.plot and self.p == 2:
            plt.pause(.2)
            self.draw_line(c='g', alpha=1, lw=3)
            plt.title("Perceptron - Fronteira de decisão")

    def predict(self, X):
        N = X.shape[1]
        Xb = np.vstack((-np.ones((1, N)), X))
        out = (self.w.T @ Xb).reshape(-1, 1)
        y = np.where(out >= 0, 1, -1)
        return y

class ADALINE:
    def __init__(self, X_train, y_train, learning_rate=1e-3, max_epoch=10000, tol=1e-5, plot=True):
        self.p, self.N = X_train.shape
        self.X_train = np.vstack((-np.ones((1, self.N)), X_train))
        self.max_epoch = max_epoch
        self.tol = tol
        self.d = y_train.reshape(-1, 1)
        self.lr = learning_rate
        self.w = np.random.random_sample((self.p + 1, 1)) - .5
        self.plot = plot
        if plot and self.p == 2:
            self.fig = plt.figure(1)
            self.ax = self.fig.add_subplot()
            self.ax.scatter(self.X_train[1, self.d[:, 0] == 1], self.X_train[2, self.d[:, 0] == 1], marker='s', s=120)
            self.ax.scatter(self.X_train[1, self.d[:, 0] == -1], self.X_train[2, self.d[:, 0] == -1], marker='o', s=120)
            self.ax.set_xlim(np.min(self.X_train[1])-1, np.max(self.X_train[1])+1)
            self.ax.set_ylim(np.min(self.X_train[2])-1, np.max(self.X_train[2])+1)
            self.x1 = np.linspace(self.ax.get_xlim()[0]-1, self.ax.get_xlim()[1]+1)
            self.draw_line()

    def draw_line(self, c='k', alpha=1, lw=2):
        if self.p != 2:
            return
        if np.isclose(self.w[2, 0], 0.0):
            return
        x2 = -self.w[1, 0] / self.w[2, 0] * self.x1 + self.w[0, 0] / self.w[2, 0]
        x2 = np.nan_to_num(x2)
        plt.plot(self.x1, x2, c=c, alpha=alpha, lw=lw)

    def activation_function(self, u):
        return 1 if u >= 0 else -1

    def EQM(self):
        eqm = 0.0
        for k in range(self.N):
            x_k = self.X_train[:, k].reshape(self.p + 1, 1)
            u_k = (self.w.T @ x_k)[0, 0]
            d_k = self.d[k, 0]
            eqm += (d_k - u_k) ** 2
        return eqm / (2 * self.N)

    def fit(self):
        epochs = 0
        EQM1 = 0.0
        EQM2 = 1.0
        self.hist_eqm = []
        while epochs < self.max_epoch and abs(EQM1 - EQM2) > self.tol:
            EQM1 = self.EQM()
            self.hist_eqm.append(EQM1)
            for k in range(self.N):
                x_k = self.X_train[:, k].reshape(self.p + 1, 1)
                u_k = (self.w.T @ x_k)[0, 0]
                d_k = self.d[k, 0]
                e_k = d_k - u_k
                self.w = self.w + self.lr * e_k * x_k
            EQM2 = self.EQM()
            if self.plot and self.p == 2:
                plt.pause(.05)
                self.draw_line(c='r', alpha=.4)
            epochs += 1

        if self.plot and self.p == 2:
            plt.pause(.05)
            self.draw_line(c='g', alpha=1, lw=3)
            plt.title("ADALINE - Fronteira de decisão")

    def predict(self, X):
        N = X.shape[1]
        Xb = np.vstack((-np.ones((1, N)), X))
        out = (self.w.T @ Xb).reshape(-1, 1)
        y = np.where(out >= 0, 1, -1)
        return y


class MLP:
    def __init__(self, p_in, hidden_layers=(8,), n_out=1, activation='tanh', learning_rate=1e-3,
                 max_epoch=1000, tol=1e-6, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.p_in = p_in
        self.hidden_layers = hidden_layers
        self.n_out = n_out
        self.activation_name = activation
        self.lr = learning_rate
        self.max_epoch = max_epoch
        self.tol = tol

        layer_dims = [p_in] + list(hidden_layers) + [n_out]
        self.W = []
        self.b = []
        for l in range(1, len(layer_dims)):
            fan_in = layer_dims[l-1]
            fan_out = layer_dims[l]
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            self.W.append(np.random.uniform(-limit, limit, size=(fan_out, fan_in)))
            self.b.append(np.zeros((fan_out, 1)))

        if activation == 'tanh':
            self.f = tanh
            self.df = dtanh
        else:
            self.f = sigmoid
            self.df = dsigmoid

        self.hist_loss = []

    def forward(self, X):
        
        A = [X]   
        Z = []
        for l in range(len(self.W)):
            z = self.W[l] @ A[-1] + self.b[l]
            Z.append(z)
            if l < len(self.W) - 1:
                a = self.f(z)
            else:
                a = z
            A.append(a)
        return Z, A

    def compute_loss(self, Y_hat, Y):
        return np.mean((Y_hat - Y)**2) / 2.0

    def backward(self, Z, A, Y):
        grads_W = [None] * len(self.W)
        grads_b = [None] * len(self.W)

        dA = (A[-1] - Y) / Y.shape[1] 

        for l in reversed(range(len(self.W))):
            if l == len(self.W) - 1:
                dZ = dA  
            else:
                dZ = dA * self.df(A[l+1])  
            grads_W[l] = dZ @ A[l].T
            grads_b[l] = np.sum(dZ, axis=1, keepdims=True)
            dA = self.W[l].T @ dZ

        return grads_W, grads_b

    def fit(self, X, Y):
       
        prev_loss = np.inf
        for epoch in range(self.max_epoch):
            Z, A = self.forward(X)
            loss = self.compute_loss(A[-1], Y)
            self.hist_loss.append(loss)

            grads_W, grads_b = self.backward(Z, A, Y)

            for l in range(len(self.W)):
                self.W[l] -= self.lr * grads_W[l]
                self.b[l] -= self.lr * grads_b[l]

            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss

    def predict(self, X, bipolar=True):
        _, A = self.forward(X)
        out = A[-1]
        if self.n_out == 1:
            if bipolar:
                return np.where(out >= 0, 1, -1)
            else:
                return np.where(out >= 0.5, 1, 0)
        else:

            idx = np.argmax(out, axis=0)
            return idx


def kmeans(X, k, max_iter=100, seed=None):

    if seed is not None:
        np.random.seed(seed)
    N = X.shape[1]
    idx = np.random.choice(N, k, replace=False)
    C = X[:, idx].copy() 

    for _ in range(max_iter):
        D = np.linalg.norm(X[:, :, None] - C[:, None, :], axis=0) 
        labels = np.argmin(D, axis=1)

        C_new = np.zeros_like(C)
        for j in range(k):
            pts = X[:, labels == j]
            if pts.size == 0:
                C_new[:, j] = X[:, np.random.randint(0, N)]
            else:
                C_new[:, j] = np.mean(pts, axis=1)

        if np.allclose(C_new, C):
            break
        C = C_new

    return C, labels

class RBFNet:
    def __init__(self, n_centers=10, sigma=None, learning_rate=1e-2, max_epoch=1000, seed=None):
        self.n_centers = n_centers
        self.sigma = sigma  
        self.lr = learning_rate
        self.max_epoch = max_epoch
        self.seed = seed
        self.centers = None
        self.W = None  
        self.hist_loss = []

    def _gauss(self, X, C, sigma):
        N = X.shape[1]
        K = C.shape[1]
        D2 = np.sum((X[:, :, None] - C[:, None, :])**2, axis=0)  
        Phi = np.exp(-D2 / (2 * sigma**2)).T  
        return Phi

    def fit(self, X, Y):
        p, N = X.shape
        if self.seed is not None:
            np.random.seed(self.seed)
        self.centers, _ = kmeans(X, self.n_centers, seed=self.seed)

        if self.sigma is None:
            if self.n_centers > 1:
                dists = []
                for i in range(self.n_centers):
                    for j in range(i+1, self.n_centers):
                        dists.append(np.linalg.norm(self.centers[:, i] - self.centers[:, j]))
                self.sigma = np.mean(dists) if len(dists) > 0 else 1.0
            else:
                self.sigma = 1.0

        out_dim = Y.shape[0]
        self.W = np.random.randn(out_dim, self.n_centers) * 0.01

        for epoch in range(self.max_epoch):
            Phi = self._gauss(X, self.centers, self.sigma)  
            Y_hat = self.W @ Phi
            loss = np.mean((Y_hat - Y)**2) / 2.0
            self.hist_loss.append(loss)

            grad_W = ((Y_hat - Y) @ Phi.T) / N
            self.W -= self.lr * grad_W

    def predict(self, X, bipolar=True):
        Phi = self._gauss(X, self.centers, self.sigma)
        out = self.W @ Phi
        if out.shape[0] == 1:
            if bipolar:
                return np.where(out >= 0, 1, -1)
            else:
                return np.where(out >= 0.5, 1, 0)
        else:
            idx = np.argmax(out, axis=0)
            return idx.reshape(1, -1)
