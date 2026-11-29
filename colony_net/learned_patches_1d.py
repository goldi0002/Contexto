"""1-D version of learned_patches.py for (multichannel) time series.

Input rows are what sensors.load returns: `channels` blocks of `length` points,
each channel already standardised. Pipeline, as in the 2-D version:
  1. sample random windows of `k` time steps (all channels together, so a patch
     is k * channels numbers) from the training series;
  2. normalise each patch per channel (subtract mean, divide by contrast) and
     learn a ZCA whitening from them;
  3. learn K detectors: 'growth' (colony-style birth of unmatched patches, winner
     drifts) followed by spherical k-means refinement, or plain 'kmeans';
  4. encode a series: response of every detector at every time position
     (shifted ReLU), max (or sum) pooled over `grid` equal time regions.
Optionally `raw` coarse samples of each channel are appended (patch normalisation
throws away the absolute level of a window; this keeps a coarse version of it).
"""
import numpy as np


def _windows(X, channels, length, k):
    S = X.reshape(len(X), channels, length)
    n = length - k + 1
    idx = np.arange(n)[:, None] + np.arange(k)[None]          # (n, k)
    return S[:, :, idx]                                        # (N, C, n, k)


def _norm(P, eps):
    """P: (..., C, k) -> per-channel mean removal + contrast normalisation, flattened."""
    P = P - P.mean(-1, keepdims=True)
    P = P / np.sqrt(P.var(-1, keepdims=True) + eps)
    return P.reshape(*P.shape[:-2], -1)


class PatchDictionary1D:
    def __init__(self, channels=1, length=64, k=12, K=64, grid=2, mode="growth",
                 n_patches=30000, iters=15, alpha=0.5, whiten=0.1, novelty=0.5,
                 eps=0.1, pool="max", raw=0, seed=0):
        self.channels, self.length, self.k, self.K, self.grid = channels, length, k, K, grid
        self.mode, self.n_patches, self.iters, self.alpha = mode, n_patches, iters, alpha
        self.whiten, self.novelty, self.eps, self.pool, self.raw, self.seed = whiten, novelty, eps, pool, raw, seed

    def _patches(self, X, rng):
        W = _windows(X, self.channels, self.length, self.k)           # (N, C, n, k)
        n = W.shape[2]
        ii = rng.integers(0, len(X), self.n_patches)
        tt = rng.integers(0, n, self.n_patches)
        return _norm(W[ii, :, tt, :].astype(np.float64), self.eps)    # (M, C*k)

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        P = self._patches(np.asarray(X), rng)
        self.mu = P.mean(0)
        w, V = np.linalg.eigh(np.cov((P - self.mu).T))
        self.W = (V * (1 / np.sqrt(w + self.whiten)) @ V.T).astype(np.float32)
        Z = ((P - self.mu) @ self.W).astype(np.float32)
        if self.mode == "growth":
            D = self._grow(Z, rng)
        else:
            D = Z[rng.choice(len(Z), self.K, replace=False)]
            D = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-8)
        self.D = self._kmeans(Z, D, rng)
        self.mu32 = self.mu.astype(np.float32)
        return self

    def _grow(self, Z, rng):
        Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
        D = np.zeros((self.K, Z.shape[1]), np.float32)
        n = 0
        for p in Zn[:20000]:
            if n:
                s = D[:n] @ p
                j = int(s.argmax())
                if s[j] >= self.novelty or n >= self.K:
                    D[j] += 0.05 * (p - D[j])
                    D[j] /= np.linalg.norm(D[j])
                    continue
            D[n] = p
            n += 1
        self.n_born = n
        if n < self.K:
            D[n:] = Zn[rng.choice(len(Zn), self.K - n, replace=False)]
        return D

    def _kmeans(self, Z, D, rng):
        for _ in range(self.iters):
            S = np.zeros_like(D)
            j = (Z @ D.T).argmax(1)
            np.add.at(S, j, Z)
            cnt = np.bincount(j, minlength=len(D))
            dead = cnt == 0
            D = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-8)
            if dead.any():
                D[dead] = Z[rng.choice(len(Z), int(dead.sum()))]
                D[dead] /= np.linalg.norm(D[dead], axis=1, keepdims=True) + 1e-8
        return D.astype(np.float32)

    def encode(self, X, chunk=200):
        X = np.asarray(X)
        n = self.length - self.k + 1
        g = min(self.grid, n)
        edges = np.linspace(0, n, g + 1).round().astype(int)
        out = []
        for i in range(0, len(X), chunk):
            xc = X[i:i + chunk]
            W = _windows(xc, self.channels, self.length, self.k).astype(np.float32)  # (B,C,n,k)
            W = np.moveaxis(W, 2, 1)                                                    # (B,n,C,k)
            P = _norm(W, self.eps)                                                      # (B,n,C*k)
            Z = (P - self.mu32) @ self.W
            A = np.maximum(Z @ self.D.T - self.alpha, 0)                                # (B,n,K)
            f = []
            for a in range(g):
                blk = A[:, edges[a]:edges[a + 1]]
                f.append(blk.sum(1) if self.pool == "sum" else blk.max(1))
            if self.raw:
                S = xc.reshape(len(xc), self.channels, self.length)
                e = np.linspace(0, self.length, self.raw + 1).round().astype(int)
                f.append(np.concatenate([S[:, :, e[a]:e[a + 1]].mean(2) for a in range(self.raw)], 1))
            out.append(np.concatenate(f, 1))
        return np.concatenate(out).astype(np.float32)
