"""Learned patch features for the colony: unsupervised dictionary of patch detectors.

No hand-built blur, no backprop. Pipeline:
  1. sample random k x k patches from training images (raw pixels);
  2. normalise each patch (subtract mean, divide by contrast) and learn a ZCA
     whitening from them (statistics only);
  3. learn K detectors with competitive learning on the whitened patches:
       mode='kmeans'  spherical k-means (winner-take-all, centre drifts to the
                      mean of the patches it wins)
       mode='growth'  colony-style: a patch nobody matches well is born as a new
                      detector (up to K), otherwise the winner drifts toward it;
                      followed by k-means refinement
  4. encode an image: response of every detector at every position
     (shifted ReLU), pooled (sum or max) over a g x g grid.
The code is then fed to cosine/PCA and Colony(vote_k=1).
"""
import numpy as np


def _extract(X, k, side=28):
    im = X.reshape(-1, side, side)
    n = side - k + 1
    cols = [im[:, r:r + n, c:c + n] for r in range(k) for c in range(k)]
    return np.stack(cols, -1)            # (N, ny, nx, k*k)


def _norm(P, eps=10.0 / 255):
    P = P - P.mean(-1, keepdims=True)
    return P / np.sqrt(P.var(-1, keepdims=True) + eps)


class PatchDictionary:
    def __init__(self, k=6, K=200, grid=3, mode="kmeans", n_patches=150000, iters=15,
                 alpha=0.5, whiten=0.1, novelty=0.5, seed=0, pool="sum"):
        self.k, self.K, self.grid, self.mode = k, K, grid, mode
        self.n_patches, self.iters, self.alpha, self.whiten = n_patches, iters, alpha, whiten
        self.novelty, self.seed, self.pool = novelty, seed, pool

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        n = 28 - self.k + 1
        ii = rng.integers(0, len(X), self.n_patches)
        ry, rx = rng.integers(0, n, self.n_patches), rng.integers(0, n, self.n_patches)
        im = X.reshape(-1, 28, 28)
        P = np.stack([im[ii, ry + a, rx + b] for a in range(self.k) for b in range(self.k)], 1)
        P = _norm(P.astype(np.float64))
        self.mu = P.mean(0)
        w, V = np.linalg.eigh(np.cov((P - self.mu).T))
        self.W = (V * (1 / np.sqrt(w + self.whiten)) @ V.T).astype(np.float32)   # ZCA
        Z = ((P - self.mu) @ self.W).astype(np.float32)
        if self.mode == "growth":
            D = self._grow(Z, rng)
        else:
            D = Z[rng.choice(len(Z), self.K, replace=False)]
            D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-8
        self.D = self._kmeans(Z, D)
        self.mu32 = self.mu.astype(np.float32)
        return self

    def _grow(self, Z, rng):
        """Colony-style: unmatched patch -> new detector; matched -> winner drifts."""
        Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
        D = np.zeros((self.K, Z.shape[1]), np.float32)
        n = 0
        for p in Zn[:40000]:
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
        if n < self.K:                                   # top up with random patches
            D[n:] = Zn[rng.choice(len(Zn), self.K - n, replace=False)]
        return D

    def _kmeans(self, Z, D):
        for _ in range(self.iters):
            S = np.zeros_like(D)
            cnt = np.zeros(len(D))
            for i in range(0, len(Z), 20000):
                z = Z[i:i + 20000]
                j = (z @ D.T).argmax(1)
                np.add.at(S, j, z)
                cnt += np.bincount(j, minlength=len(D))
            dead = cnt == 0
            D = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-8)
            if dead.any():
                D[dead] = Z[np.random.default_rng(1).choice(len(Z), int(dead.sum()))]
                D[dead] /= np.linalg.norm(D[dead], axis=1, keepdims=True) + 1e-8
        return D.astype(np.float32)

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
