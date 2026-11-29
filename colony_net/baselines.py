"""Reference classifiers to compare the colony against (honestly)."""
import math
from collections import Counter


def knn_predict(Xtr, Ytr, x, k=5):
    near = sorted(range(len(Xtr)), key=lambda i: sum((a - b) ** 2 for a, b in zip(Xtr[i], x)))[:k]
    votes = {}
    for i in near:
        votes[Ytr[i]] = votes.get(Ytr[i], 0) + 1
    return max(votes, key=votes.get)


def knn_accuracy(Xtr, Ytr, Xte, Yte, k=5):
    try:
        import numpy as np
    except ImportError:
        return sum(knn_predict(Xtr, Ytr, x, k) == y for x, y in zip(Xte, Yte)) / len(Xte)
    A, B = np.asarray(Xtr, np.float32), np.asarray(Xte, np.float32)
    yt = np.asarray(Ytr)
    pred = []
    for i in range(0, len(B), 500):  # chunked so big datasets fit in memory
        Bc = B[i:i + 500]
        d2 = (Bc * Bc).sum(1)[:, None] - 2 * Bc @ A.T + (A * A).sum(1)[None, :]
        near = np.argpartition(d2, k, axis=1)[:, :k]
        pred += [Counter(yt[row].tolist()).most_common(1)[0][0] for row in near]
    return float(np.mean(np.asarray(pred) == np.asarray(Yte)))


class MLP:
    """Ordinary backprop network (numpy), 2 hidden tanh layers, Adam."""

    def __init__(self, n_in, n_classes, hidden=32, seed=0):
        import numpy as np
        self.np = np
        rng = np.random.default_rng(seed)
        sizes = [n_in, hidden, hidden, n_classes]
        self.W = [rng.normal(0, 1 / math.sqrt(a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.n_classes = n_classes

    def _forward(self, X):
        np = self.np
        acts = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            acts.append(np.tanh(z) if i < len(self.W) - 1 else z)
        return acts

    def fit(self, X, Y, steps=3000, lr=0.01, batch=None):
        np = self.np
        X, Y = np.array(X, dtype=float), np.array(Y)
        Xall, Yall = X, Y
        rng = np.random.default_rng(0)
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        for t in range(1, steps + 1):
            if batch:
                pick = rng.integers(0, len(Xall), batch)
                X, Y = Xall[pick], Yall[pick]
            onehot = np.eye(self.n_classes)[Y]
            acts = self._forward(X)
            logits = acts[-1]
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            d = (p - onehot) / len(X)
            gW, gb = [], []
            for i in reversed(range(len(self.W))):
                gW.insert(0, acts[i].T @ d)
                gb.insert(0, d.sum(0))
                if i:
                    d = (d @ self.W[i].T) * (1 - acts[i] ** 2)
            for j, (p_, g) in enumerate(zip(params, gW + gb)):
                m[j] = 0.9 * m[j] + 0.1 * g
                v[j] = 0.999 * v[j] + 0.001 * g * g
                p_ -= lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)
        return self

    def accuracy(self, X, Y):
        pred = self._forward(self.np.array(X))[-1].argmax(1)
        return float((pred == self.np.array(Y)).mean())


class OnlineMLP:
    """One-hidden-layer network trained by plain SGD, one sample at a time."""

    def __init__(self, n_in, n_classes, hidden=32, lr=0.05, seed=0):
        import numpy as np
        self.np = np
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 1 / math.sqrt(n_in), (n_in, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 1 / math.sqrt(hidden), (hidden, n_classes))
        self.b2 = np.zeros(n_classes)
        self.lr = lr

    def _fwd(self, x):
        h = self.np.tanh(x @ self.W1 + self.b1)
        return h, h @ self.W2 + self.b2

    def predict(self, x):
        return int(self._fwd(self.np.asarray(x))[1].argmax())

    def predict_many(self, X):
        return [self.predict(x) for x in X]

    def learn(self, x, y):
        np = self.np
        x = np.asarray(x)
        h, z = self._fwd(x)
        p = np.exp(z - z.max())
        p /= p.sum()
        p[y] -= 1.0
        dh = (self.W2 @ p) * (1 - h * h)
        self.W2 -= self.lr * np.outer(h, p)
        self.b2 -= self.lr * p
        self.W1 -= self.lr * np.outer(x, dh)
        self.b1 -= self.lr * dh

    def fit(self, X, Y, epochs=3, seed=0):
        order = list(range(len(X)))
        rng = self.np.random.default_rng(seed)
        for _ in range(epochs):
            rng.shuffle(order)
            for i in order:
                self.learn(X[i], Y[i])
        return self

    def accuracy(self, X, Y):
        return sum(p == y for p, y in zip(self.predict_many(X), Y)) / len(Y)
