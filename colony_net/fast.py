"""Fast colony: cells organised into regions so a query touches only a few cells.

A trained Colony answers a query by comparing it with *every* cell. That is
wasteful: almost all cells are nowhere near the query. FastColony groups cells
into regions (k-means over the cell centers) and answers in two steps:

    1. route:  compare the query with the few dozen region centers and keep the
               closest `probe` regions
    2. decide: compare the query only with the cells inside those regions and
               let the strongest cell decide

Work per query drops from (number of cells) to roughly
(number of regions + probe * cells per region), about 2*sqrt(n) for n cells.

Requires numpy. Built from an already trained Colony.
"""
import numpy as np


def _kmeans(X, k, iters=8, seed=0):
    rng = np.random.default_rng(seed)
    G = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        d2 = (X * X).sum(1)[:, None] - 2 * X @ G.T + (G * G).sum(1)[None, :]
        owner = d2.argmin(1)
        for g in range(k):
            members = X[owner == g]
            if len(members):
                G[g] = members.mean(0)
    d2 = (X * X).sum(1)[:, None] - 2 * X @ G.T + (G * G).sum(1)[None, :]
    return G, d2.argmin(1)


class FastColony:
    def __init__(self, colony, regions=None, probe=5):
        n = colony.n
        C = colony.C[:n].astype(np.float32)
        k = regions or max(1, int(round(np.sqrt(n))))
        G, owner = _kmeans(C, k)
        order = np.argsort(owner, kind="stable")          # cells of a region sit side by side
        self.C = C[order]
        self.R = colony.R[:n][order].astype(np.float32)
        self.Y = colony.Y[:n][order]
        counts = np.bincount(owner, minlength=k)
        self.start = np.concatenate([[0], np.cumsum(counts)])
        self.G = G.astype(np.float32)
        self.G2 = (self.G * self.G).sum(1)
        self.probe = min(probe, k)
        self.N2 = (self.C * self.C).sum(1)
        self.invR2 = 1.0 / (2 * self.R * self.R)

    @property
    def n_regions(self):
        return len(self.G)

    def _cells(self, regions):
        return np.concatenate([np.arange(self.start[g], self.start[g + 1]) for g in regions])

    def predict(self, x):
        x = np.asarray(x, dtype=np.float32)
        near = np.argpartition(self.G2 - 2 * (self.G @ x), self.probe - 1)[:self.probe] \
            if self.probe < len(self.G) else np.arange(len(self.G))
        idx = self._cells(near)
        d2 = self.N2[idx] - 2 * (self.C[idx] @ x) + x @ x
        return int(self.Y[idx[int(np.argmin(d2 * self.invR2[idx]))]])  # strongest cell = smallest d2/R2

    def predict_many(self, X):
        return [self.predict(x) for x in np.asarray(X, dtype=np.float32)]

    def accuracy(self, X, Y):
        return sum(p == y for p, y in zip(self.predict_many(X), Y)) / len(Y)
