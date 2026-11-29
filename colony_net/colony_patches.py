"""Colony-native patch dictionary: detectors are cells that live by the colony rules,
learned online from a stream of patches. No labels, no k-means, no batch refinement.

Same front end as learned_patches.PatchDictionary (k x k patches, mean/contrast
normalisation, ZCA whitening from statistics, shifted-ReLU response, pooled grid),
so `fit(X)` / `encode(X)` are drop-in.

Each detector cell has a unit centre in whitened patch space, an energy and an age
(win count).  For every patch p of the stream (unit-normalised):
  birth     if no detector has cosine >= novelty (and room < K): p becomes a cell.
  contact   the winner j drifts toward p with rate max(lr_min, 1/(age+2)) (so a young
            cell moves fast, an old cell is stable) and gains `gain` energy.
  inhibit   the `n_runners` best runners-up that also match (cosine >= novelty) lose
            `inhibit` energy (lateral inhibition / competition).
  decay     every cell loses `decay` energy per patch seen (metabolism); a cell that
            rarely wins starves.  Energy is capped at `e_max`.
  mitosis   a cell with energy >= e_split whose wins are spread out (running mean
            cosine of its wins < spread) splits: the current patch becomes a second
            cell (needs room); both halve their energy.
  death     energy < 0 -> the cell is removed.  (Cap K: when full, an unmatched patch
            just drifts the winner.)
  dormancy  (optional, `dormant=True`) a cell that would die is kept frozen and
            asleep for the rest of the stream instead (it still encodes, never wins).
"""
import numpy as np

from learned_patches import _extract, _norm


class ColonyPatches:
    def __init__(self, k=6, K=200, grid=3, n_patches=150000, passes=1, alpha=1.0, whiten=0.1,
                 novelty=0.5, lr_min=0.01, gain=1.0, decay=0.002, inhibit=0.0, n_runners=2,
                 e0=2.0, e_max=50.0, e_split=None, spread=0.6, dormant=False, seed=0, pool="max"):
        self.k, self.K, self.grid, self.n_patches, self.passes = k, K, grid, n_patches, passes
        self.alpha, self.whiten, self.novelty, self.lr_min = alpha, whiten, novelty, lr_min
        self.gain, self.decay, self.inhibit, self.n_runners = gain, decay, inhibit, n_runners
        self.e0, self.e_max, self.e_split, self.spread = e0, e_max, e_split, spread
        self.dormant, self.seed, self.pool = dormant, seed, pool

    def _sample(self, X, rng, n):
        m = 28 - self.k + 1
        ii = rng.integers(0, len(X), n)
        ry, rx = rng.integers(0, m, n), rng.integers(0, m, n)
        im = X.reshape(-1, 28, 28)
        P = np.stack([im[ii, ry + a, rx + b] for a in range(self.k) for b in range(self.k)], 1)
        return _norm(P.astype(np.float64))

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        P = self._sample(X, rng, self.n_patches)
        self.mu = P.mean(0)
        w, V = np.linalg.eigh(np.cov((P - self.mu).T))
        self.W = (V * (1 / np.sqrt(w + self.whiten)) @ V.T).astype(np.float32)
        self.mu32 = self.mu.astype(np.float32)
        d = P.shape[1]
        Kc = self.K
        D = np.zeros((Kc, d), np.float32)
        E = np.zeros(Kc)
        age = np.zeros(Kc)
        tight = np.zeros(Kc)       # running mean cosine of this cell's wins
        asleep = np.zeros(Kc, bool)
        n = 0
        self.n_born = self.n_split = self.n_dead = 0
        e_split = self.e_split if self.e_split is not None else 0.5 * self.e_max
        for ps in range(self.passes):
            Z = ((P if ps == 0 else self._sample(X, rng, self.n_patches)) - self.mu) @ self.W
            Z = (Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)).astype(np.float32)
            for p in Z:
                if n:
                    s = D[:n] @ p
                    if asleep[:n].any():
                        s = np.where(asleep[:n], -2.0, s)
                    j = int(s.argmax())
                    sj = s[j]
                else:
                    sj = -2.0
                if sj < self.novelty and n < Kc:               # birth
                    D[n] = p; E[n] = self.e0; age[n] = 0; tight[n] = 1.0; asleep[n] = False
                    n += 1; self.n_born += 1
                    E[:n] -= self.decay
                elif n:
                    # contact: winner drifts and feeds
                    lr = max(self.lr_min, 1.0 / (age[j] + 2))
                    D[j] += lr * (p - D[j]); D[j] /= np.linalg.norm(D[j]) + 1e-8
                    age[j] += 1
                    tight[j] += (sj - tight[j]) * max(0.02, 1.0 / (age[j] + 1))
                    E[:n] -= self.decay
                    E[j] = min(self.e_max, E[j] + self.gain + self.decay)
                    if self.inhibit > 0:                       # lateral inhibition
                        s[j] = -2
                        r = np.argpartition(s, -min(self.n_runners, n - 1))[-self.n_runners:] if n > 1 else []
                        for q in r:
                            if s[q] >= self.novelty:
                                E[q] -= self.inhibit
                    # mitosis
                    if E[j] >= e_split and tight[j] < self.spread and n < Kc and sj < 0.95:
                        D[n] = p; E[n] = E[j] / 2; E[j] /= 2; age[n] = 0; tight[n] = 1.0
                        tight[j] = 1.0; asleep[n] = False
                        n += 1; self.n_split += 1
                # death (or dormancy)
                dead = np.where((E[:n] < 0) & ~asleep[:n])[0]
                if len(dead):
                    if self.dormant:
                        asleep[dead] = True; E[dead] = 0
                    else:
                        for q in dead[::-1]:
                            n -= 1
                            D[q], E[q], age[q], tight[q], asleep[q] = D[n], E[n], age[n], tight[n], asleep[n]
                            self.n_dead += 1
        self.D = D[:n].copy()
        self.n_alive = n
        self.n_asleep = int(asleep[:n].sum())
        self.age = age[:n].copy()
        return self

    def encode(self, X, chunk=500):
        out = []
        n = 28 - self.k + 1
        edges = np.linspace(0, n, self.grid + 1).round().astype(int)
        for i in range(0, len(X), chunk):
            P = _norm(_extract(X[i:i + chunk], self.k).astype(np.float32))
            sh = P.shape
            Z = (P.reshape(-1, sh[-1]) - self.mu32) @ self.W
            A = np.maximum(Z @ self.D.T - self.alpha, 0).reshape(sh[0], sh[1], sh[2], -1)
            f = []
            for a in range(self.grid):
                for b in range(self.grid):
                    blk = A[:, edges[a]:edges[a + 1], edges[b]:edges[b + 1]]
                    f.append(blk.sum((1, 2)) if self.pool == "sum" else blk.max((1, 2)))
            out.append(np.concatenate(f, 1))
        return np.concatenate(out).astype(np.float32)
