"""Subspace colony: cells that cover a small flat patch of input space, not a point.

A point cell stores one example-like center, so covering the many ways a digit can
slant, thicken or shift takes hundreds of cells. A subspace cell also learns the
few directions in which its own class varies around it, and measures distance
to that patch:

    dist^2 = |z|^2 - (1 - lam) * |U z|^2          z = x - center

Movement *along* the learned directions is cheap (weighted by lam), movement
*away* from them costs full price. One cell can therefore recognise a whole
family of variations of a digit that a point cell would need many copies for.

The rest is the colony: cells are born where the colony is wrong, learn from
samples of their own class, shrink away from enemy classes, and die when useless.
Each cell keeps a weighted running mean and scatter matrix of the samples it
wins; at the end of every epoch its directions are refreshed from them.

Requires numpy.
"""
import random

import numpy as np


class SubspaceColony:
    def __init__(self, dirs=4, lam=0.2, r0=0.445, r_min=0.053, gain=0.4, pain=0.8,
                 shrink=0.5, decay=0.85, max_cells=2000, min_weight=3.0, seed=0):
        self.m, self.lam = dirs, lam
        self.r0, self.r_min = r0, r_min
        self.gain, self.pain, self.shrink, self.decay = gain, pain, shrink, decay
        self.max_cells, self.min_weight = max_cells, min_weight
        self.rng = random.Random(seed)
        self.n = 0
        self.C = None

    # ---- storage ----------------------------------------------------------
    def _alloc(self, d):
        cap = self.max_cells + 1
        self.d = d
        self.C = np.zeros((cap, d))
        self.U = np.zeros((cap, self.m, d))        # learned directions (rows)
        self.UC = np.zeros((cap, self.m))          # U @ center, cached
        self.S = np.zeros((cap, d, d))             # weighted scatter of won samples
        self.Wt = np.ones(cap)                     # total weight behind mean / scatter
        self.R = np.ones(cap)
        self.Y = np.zeros(cap, dtype=np.int64)
        self.E = np.zeros(cap)
        self.H = np.zeros(cap, dtype=np.int64)
        self.N2 = np.zeros(cap)

    def _add(self, x, r, y):
        i = self.n
        self.C[i], self.R[i], self.Y[i], self.E[i], self.H[i] = x, r, y, 1.0, 0
        self.U[i] = 0.0
        self.UC[i] = 0.0
        self.S[i] = 0.0
        self.Wt[i] = 1.0
        self.N2[i] = float(x @ x)
        self.n += 1

    # ---- inference --------------------------------------------------------
    def _dist2(self, X, cells=None):
        """(samples x cells) squared distance to each cell's patch (all cells by default)."""
        m = self.m
        if cells is None:
            cells = slice(0, self.n)
        C, U, UC, N2 = self.C[cells], self.U[cells], self.UC[cells], self.N2[cells]
        k = len(C)
        z2 = (X * X).sum(1)[:, None] - 2 * X @ C.T + N2[None, :]
        P = (X @ U.reshape(k * m, self.d).T).reshape(len(X), k, m) - UC[None]
        return np.maximum(z2 - (1 - self.lam) * (P * P).sum(2), 0.0)

    def _activations(self, X):
        return np.exp(-self._dist2(X) / (2 * self.R[:self.n] ** 2)[None, :])

    def predict_many(self, X):
        X = np.asarray(X, dtype=float)
        out = []
        for i in range(0, len(X), 500):
            A = self._activations(X[i:i + 500])
            out += [int(v) for v in self.Y[:self.n][A.argmax(1)]]
        return out

    def predict(self, x):
        return self.predict_many([x])[0]

    def accuracy(self, X, Y):
        return sum(p == y for p, y in zip(self.predict_many(X), Y)) / len(Y)

    # ---- learning ---------------------------------------------------------
    def _birth(self, x, y):
        r, n = self.r0, self.n
        enemy = self.Y[:n] != y
        if enemy.any():
            d2 = self._dist2(x[None, :])[0]
            r = min(r, float(np.sqrt(d2[enemy].min())) * 0.5)
        if n < self.max_cells:
            self._add(x, max(r, self.r_min), y)

    def learn(self, x, y):
        x = np.asarray(x, dtype=float)
        if self.C is None:
            self._alloc(len(x))
        own_best, wrong = 0.0, True
        if self.n:
            a = self._activations(x[None, :])[0]
            idx = np.nonzero(a >= 0.02)[0]
            if len(idx):
                af = a[idx]
                self.H[idx] += 1
                own = self.Y[idx] == y
                io, ao, ie, ae = idx[own], af[own], idx[~own], af[~own]
                if len(io):
                    own_best = float(ao.max())
                    self.E[io] += self.gain * ao
                    self.Wt[io] += ao                                    # weighted running mean
                    delta = x - self.C[io]
                    self.C[io] += (ao / self.Wt[io])[:, None] * delta
                    after = x - self.C[io]
                    self.S[io] += ao[:, None, None] * delta[:, :, None] * after[:, None, :]
                    self.N2[io] = (self.C[io] ** 2).sum(1)
                    self.UC[io] = np.einsum("nmd,nd->nm", self.U[io], self.C[io])
                if len(ie):
                    self.E[ie] -= self.pain * ae
                    self.R[ie] = np.maximum(self.r_min, self.R[ie] * (1 - self.shrink * ae))
                wrong = self.Y[idx[int(af.argmax())]] != y
        if wrong or own_best < 0.3:
            self._birth(x, y)

    def _refresh_directions(self):
        """Top-m directions of variation from each cell's scatter matrix."""
        n = self.n
        ok = np.nonzero(self.Wt[:n] >= self.min_weight)[0]
        if not len(ok):
            return
        cov = self.S[ok] / self.Wt[ok][:, None, None]
        vals, vecs = np.linalg.eigh(cov)                      # ascending
        top = vecs[:, :, ::-1][:, :, :self.m]                 # (cells, d, m), strongest first
        self.U[ok] = np.transpose(top, (0, 2, 1))
        self.UC[:n] = np.einsum("nmd,nd->nm", self.U[:n], self.C[:n])

    def end_epoch(self):
        n = self.n
        played = self.H[:n] > 0
        self.E[:n][played] *= self.decay
        alive = ~(played & (self.E[:n] < 0))
        k = int(alive.sum())
        for arr in (self.C, self.U, self.UC, self.S, self.Wt, self.R, self.Y, self.E, self.N2):
            arr[:k] = arr[:n][alive]
        self.H[:] = 0
        self.n = k
        self._refresh_directions()

    def fit(self, X, Y, epochs=5, log=None):
        X = np.asarray(X, dtype=float)
        order = list(range(len(X)))
        for ep in range(epochs):
            self.rng.shuffle(order)
            for i in order:
                self.learn(X[i], Y[i])
            self.end_epoch()
            if log:
                log(ep, self)
        return self
