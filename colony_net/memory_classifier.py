"""FixedMemoryClassifier: learns online, in one pass, with a hard cap on stored vectors.

    clf = FixedMemoryClassifier(max_cells=1500)
    clf.partial_fit(X_batch, labels)        # any time, new labels allowed
    clf.predict(X)

Inside is a Colony with quota=True: every class gets max_cells / (classes seen) cells, a sample moves its nearest
same-class cell (running mean) or, if the class is full, the class's two closest cells merge to make room. Prediction
is a soft vote over all cells: score(class) = sum over its cells of exp(-(d2 - d2_min) / temperature).
Measured against kNN with the same number of stored vectors: benchmark_quota.py, benchmark_quota_mnist.py.
Features should be roughly unit length (normalize=True does it for you); the best temperature differs by data (0.03 MNIST, 0.1 Banking77): call tune_temperature on a few held-out samples.
"""
import numpy as np

from colony import Colony, npz_path


class FixedMemoryClassifier:
    def __init__(self, max_cells=1500, temperature=0.03, quota_gate=1.0, normalize=True, seed=0):
        self.max_cells, self.temperature, self.quota_gate = max_cells, temperature, quota_gate
        self.normalize, self.seed = normalize, seed
        self.colony, self.classes_ = None, []

    def _x(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if self.normalize:
            X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        return X

    def partial_fit(self, X, y):
        X, y = self._x(X), list(y)
        for label in y:
            if label not in self.classes_:
                self.classes_.append(label)
        if self.colony is None:
            self.colony = Colony(max_cells=self.max_cells, quota=True, quota_gate=self.quota_gate,
                                 r_min=1e-3, seed=self.seed)
        self.colony.fit(X, [self.classes_.index(label) for label in y], epochs=1)
        return self

    def fit(self, X, y):
        self.colony, self.classes_ = None, []
        return self.partial_fit(X, y)

    def _scores(self, X):
        c = self.colony
        D = c._dist2(self._x(X))
        W = np.exp(-(D - D.min(1, keepdims=True)) / self.temperature)
        onehot = np.zeros((c.n, len(self.classes_)))
        onehot[np.arange(c.n), c.Y[:c.n]] = 1.0     # one matrix product instead of one sum per class
        return W @ onehot

    def predict(self, X):
        out = []
        X = np.atleast_2d(np.asarray(X, dtype=float))
        for i in range(0, len(X), 500):
            out += [self.classes_[k] for k in self._scores(X[i:i + 500]).argmax(1)]
        return out

    def tune_temperature(self, X_val, y_val, grid=(0.01, 0.03, 0.1, 0.3)):
        """Pick the temperature that scores best on held-out samples (0.1 suited Banking77, 0.03 MNIST)."""
        best = max(grid, key=lambda T: (setattr(self, "temperature", T), self.score(X_val, y_val))[1])
        self.temperature = best
        return best

    def score(self, X, y):
        return float(np.mean([p == t for p, t in zip(self.predict(X), y)]))

    def memory(self):
        c = self.colony
        return dict(cells=int(c.n), numbers_in_cells=int(c.n * (c.C.shape[1] + 1)))

    def save(self, path):
        c = self.colony
        np.savez(npz_path(path, add=True), C=c.C[:c.n], Y=c.Y[:c.n], E=c.E[:c.n], R=c.R[:c.n], classes=np.array(self.classes_, dtype=object),
                 max_cells=self.max_cells, temperature=self.temperature, quota_gate=self.quota_gate,
                 normalize=self.normalize, seed=self.seed)

    @classmethod
    def load(cls, path):
        z = np.load(npz_path(path), allow_pickle=True)
        self = cls(int(z["max_cells"]), float(z["temperature"]), float(z["quota_gate"]), bool(z["normalize"]), int(z["seed"]))
        self.classes_ = list(z["classes"])
        n = len(z["C"])
        c = Colony(max_cells=self.max_cells, quota=True, quota_gate=self.quota_gate, r_min=1e-3, seed=self.seed)
        c._alloc(z["C"].shape[1])
        for name in ("C", "Y", "E", "R"):
            getattr(c, name)[:n] = z[name]
        c.N2[:n] = (c.C[:n] ** 2).sum(1)
        c.n = n
        self.colony = c
        return self
