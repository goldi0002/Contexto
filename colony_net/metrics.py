"""Different ways to measure "how far apart are two images".

The colony compares inputs with plain Euclidean distance. Instead of changing the
colony, each measure here is a transform applied to the inputs first, so that
Euclidean distance in the new space means something else:

  blur        tolerant to small shifts and thickness changes
  cosine      compares the *shape* of the ink, ignoring overall brightness/amount
  pca         distances measured along the directions where digits actually vary
              (alpha=0: plain projection; alpha=1: fully whitened)
Transforms can be chained with compose().
"""
import numpy as np


def _gauss_kernel(sigma):
    half = max(1, int(3 * sigma))
    x = np.arange(-half, half + 1)
    k = np.exp(-x * x / (2 * sigma * sigma))
    return k / k.sum()


def blur(X, sigma=1.0, side=28):
    """Gaussian-blur flat square images (rows of X)."""
    k = _gauss_kernel(sigma)
    half = len(k) // 2
    im = X.reshape(-1, side, side)
    p = np.pad(im, ((0, 0), (half, half), (half, half)))
    tmp = sum(k[i] * p[:, i:i + side, :] for i in range(len(k)))          # vertical pass
    out = sum(k[i] * tmp[:, :, i:i + side] for i in range(len(k)))        # horizontal pass
    return out.reshape(len(X), -1).astype(np.float32)


def cosine(X):
    """Scale every vector to length 1 so only its direction matters."""
    return (X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)).astype(np.float32)


class PCA:
    def __init__(self, n=50, alpha=0.0):
        self.n, self.alpha = n, alpha

    def fit(self, X):
        self.mean = X.mean(0)
        _, s, vt = np.linalg.svd(X[:20000] - self.mean, full_matrices=False)
        self.V = vt[:self.n].T
        sd = s[:self.n] / np.sqrt(min(len(X), 20000))
        self.scale = (sd ** -self.alpha).astype(np.float32)
        return self

    def __call__(self, X):
        return ((X - self.mean) @ self.V * self.scale).astype(np.float32)


def compose(*fs):
    def run(X):
        for f in fs:
            X = f(X)
        return X
    return run
