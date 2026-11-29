"""Colony network: a classifier made of living cells instead of layers.

No weight matrices, no backpropagation, no gradients. The "network" is a
population of cells. Each cell owns a territory (a center and a radius) and
votes for one class. Cells are born, fight over borders, split and die:

  birth    A sample nobody covers correctly spawns a new cell on top of it. The
           newborn's territory is capped at half the distance to the nearest
           enemy cell, so it respects borders that already exist.
  contact  A cell that fires on a sample of its own class gains energy and
           drifts toward it. A cell that fires on a sample of another class
           loses energy and its territory shrinks (it retreats from the border).
  mitosis  A cell with a lot of energy is busy and must be covering a big,
           varied region, so it splits into two smaller cells that can refine it.
  death    Cells that end up with negative energy die. Cells that nothing
           touched stay dormant and keep their energy, so old knowledge is not
           erased when new classes arrive.

Cells are stored in numpy arrays, so each sample is processed against all cells
at once. Requires numpy.
"""
import random
from collections import namedtuple

import numpy as np

CellView = namedtuple("CellView", "c r y e")


class Colony:
    def __init__(self, r0=0.25, r_min=0.02, gain=0.4, pain=0.8, pull=0.05,
                 shrink=0.5, decay=0.85, split_at=6.0, max_cells=400, seed=0,
                 adaptive=False, beta=0.05, w_clip=(0.2, 5.0), vote_k=None):
        self.r0, self.r_min = r0, r_min
        self.gain, self.pain, self.pull, self.shrink = gain, pain, pull, shrink
        self.decay, self.split_at, self.max_cells = decay, split_at, max_cells
        self.rng = random.Random(seed)
        self.n = 0
        self.C = self.R = self.Y = self.E = self.H = self.N2 = None
        self.adaptive, self.beta, self.w_clip = adaptive, beta, w_clip
        self.vote_k = vote_k  # None: every firing cell votes; k: only the k strongest cells vote
        self.V = self.D = self.W = self.KP = self.KN = None

    # ---- storage ----------------------------------------------------------
    def _alloc(self, dim):
        cap = self.max_cells + 1
        self.C = np.zeros((cap, dim))
        self.R = np.ones(cap)
        self.Y = np.zeros(cap, dtype=np.int64)
        self.E = np.zeros(cap)
        self.H = np.zeros(cap, dtype=np.int64)
        self.N2 = np.zeros(cap)  # cached squared length of each center
        if self.adaptive:  # each cell's own way of measuring distance
            v0 = 4 * self.r0 ** 2 / dim
            self.V = np.full((cap, dim), v0)   # spread of its own class around it
            self.D = np.full((cap, dim), v0)   # spread of enemy samples around it
            self.W = np.ones((cap, dim))       # per-dimension weight = enemy / own spread
            self.KP = np.zeros(cap)
            self.KN = np.zeros(cap)

    def _add(self, c, r, y, e=1.0):
        i = self.n
        self.C[i], self.R[i], self.Y[i], self.E[i], self.H[i] = c, r, y, e, 0
        self.N2[i] = float(self.C[i] @ self.C[i])
        if self.adaptive:
            v0 = 4 * self.r0 ** 2 / self.C.shape[1]
            self.V[i] = self.D[i] = v0
            self.W[i] = 1.0
            self.KP[i] = self.KN[i] = 0.0
        self.n += 1

    @property
    def cells(self):
        """Read-only snapshot of the cells (for inspection and tests)."""
        return [CellView(self.C[i].copy(), float(self.R[i]), int(self.Y[i]), float(self.E[i]))
                for i in range(self.n)]

    # ---- inference --------------------------------------------------------
    def _activations(self, X):
        """Matrix (samples x cells) of how strongly each cell fires."""
        C, R = self.C[:self.n], self.R[:self.n]
        if self.adaptive:
            W = self.W[:self.n]
            d2 = (X * X) @ W.T - 2 * X @ (W * C).T + (W * C * C).sum(1)[None, :]
        else:
            d2 = (X * X).sum(1)[:, None] - 2 * X @ C.T + self.N2[:self.n][None, :]
        return np.exp(-np.maximum(d2, 0.0) / (2 * R * R)[None, :])

    def predict_many(self, X, floor=0.02):
        """Predicted class for each row of X.

        vote_k=None: every cell that fires votes, weighted by activation and
        energy (None where no cell fires). vote_k=k: only the k most strongly
        firing cells vote, weighted by activation; always gives an answer."""
        X = np.asarray(X, dtype=float)
        if self.n == 0:
            return [None] * len(X)
        out = []
        for i in range(0, len(X), 1000):
            A = self._activations(X[i:i + 1000])
            out += self._decide(A, floor)
        return out

    def _decide(self, A, floor):
        Yc = self.Y[:self.n]
        classes = np.unique(Yc)
        if self.vote_k:
            k = min(self.vote_k, self.n)
            top = np.argpartition(-A, k - 1, axis=1)[:, :k]
            w = np.take_along_axis(A, top, 1)
            S = np.stack([(w * (Yc[top] == c)).sum(1) for c in classes], axis=1)
            return [int(c) for c in classes[S.argmax(1)]]
        A = np.where(A >= floor, A, 0.0)
        W = A * np.maximum(self.E[:self.n], 0.1)[None, :]
        S = np.stack([W[:, Yc == c].sum(1) for c in classes], axis=1)
        fired = (A > 0).any(1)
        best = classes[S.argmax(1)]
        return [int(b) if f else None for b, f in zip(best, fired)]

    def predict(self, x):
        return self.predict_many([x])[0]

    def scores(self, x, floor=0.02):
        if self.n == 0:
            return {}
        a = self._activations(np.asarray([x], dtype=float))[0]
        idx = np.nonzero(a >= floor)[0]
        votes = {}
        for c in np.unique(self.Y[idx]):
            m = idx[self.Y[idx] == c]
            votes[int(c)] = float((a[m] * np.maximum(self.E[m], 0.1)).sum())
        return votes

    # ---- learning ---------------------------------------------------------
    def _birth(self, x, y):
        r = self.r0
        n = self.n
        enemy = self.Y[:n] != y
        if enemy.any():
            d2 = self.N2[:n] - 2 * (self.C[:n] @ x) + x @ x
            r = min(r, float(np.sqrt(max(d2[enemy].min(), 0.0))) * 0.5)
        if n < self.max_cells:
            self._add(x, max(r, self.r_min), y)

    def _track(self, S, K, rows, a, x):
        """Running average of how far samples (weighted by activation) deviate,
        dimension by dimension, from each cell's center."""
        dev2 = (x - self.C[rows]) ** 2
        rate = np.maximum(a / (K[rows] + 1.0), self.beta * a)[:, None]
        S[rows] += rate * (dev2 - S[rows])
        K[rows] += a

    def _reweigh(self, rows):
        """A cell trusts the dimensions where its own class is tight and
        enemies are far: weight = enemy spread / own-class spread."""
        V, D = self.V[rows], self.D[rows]
        e0 = 0.1 * (V.mean(1) + D.mean(1)) / 2
        ratio = (D + e0[:, None]) / (V + e0[:, None])
        ratio /= ratio.mean(1, keepdims=True)
        self.W[rows] = np.clip(ratio, *self.w_clip)

    def learn(self, x, y):
        x = np.asarray(x, dtype=float)
        if self.C is None:
            self._alloc(len(x))
        own_best = 0.0
        wrong = True
        if self.n:
            a = self._activations(x[None, :])[0]
            idx = np.nonzero(a >= 0.02)[0]
            if len(idx):
                af = a[idx]
                self.H[idx] += 1
                own = self.Y[idx] == y
                io, ao = idx[own], af[own]
                ie, ae = idx[~own], af[~own]
                if len(io):
                    own_best = float(ao.max())
                    if self.adaptive:
                        self._track(self.V, self.KP, io, ao, x)
                    self.E[io] += self.gain * ao
                    self.C[io] += (self.pull * ao)[:, None] * (x - self.C[io])
                    self.N2[io] = (self.C[io] ** 2).sum(1)
                if len(ie):
                    if self.adaptive:
                        self._track(self.D, self.KN, ie, ae, x)
                    self.E[ie] -= self.pain * ae
                    self.R[ie] = np.maximum(self.r_min, self.R[ie] * (1 - self.shrink * ae))
                if self.adaptive:
                    self._reweigh(idx)
                if self.vote_k:
                    top = np.argsort(-af)[:self.vote_k]
                    w, labs = af[top], self.Y[idx][top]
                else:
                    w, labs = af * np.maximum(self.E[idx], 0.1), self.Y[idx]
                classes = np.unique(labs)
                votes = [w[labs == c].sum() for c in classes]
                wrong = classes[int(np.argmax(votes))] != y
        if wrong or own_best < 0.3:
            self._birth(x, y)

    def end_epoch(self):
        """Metabolism: only cells that were in play this epoch age."""
        n = self.n
        played = self.H[:n] > 0
        self.E[:n][played] *= self.decay
        alive = ~(played & (self.E[:n] < 0))
        k = int(alive.sum())
        arrs = [self.C, self.R, self.Y, self.E, self.N2]
        if self.adaptive:
            arrs += [self.V, self.D, self.W, self.KP, self.KN]
        for arr in arrs:
            arr[:k] = arr[:n][alive]
        self.H[:] = 0
        self.n = k
        for i in range(k):  # mitosis
            if self.E[i] > self.split_at and self.n < self.max_cells:
                self.E[i] /= 2
                self.R[i] = max(self.r_min, self.R[i] * 0.7)
                jitter = np.array([self.rng.gauss(0, self.R[i] * 0.5) for _ in range(self.C.shape[1])])
                twin = self.C[i] - jitter
                self.C[i] += jitter
                self.N2[i] = float(self.C[i] @ self.C[i])
                self._add(twin, self.R[i], self.Y[i], self.E[i])
                if self.adaptive:
                    j = self.n - 1
                    self.V[j], self.D[j], self.W[j] = self.V[i], self.D[i], self.W[i]
                    self.KP[j], self.KN[j] = self.KP[i], self.KN[i]

    def fit(self, X, Y, epochs=15, log=None):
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

    def accuracy(self, X, Y):
        return sum(p == y for p, y in zip(self.predict_many(X), Y)) / len(Y)
