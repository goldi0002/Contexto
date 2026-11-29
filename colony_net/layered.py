"""Layered colony: two stacked colonies with a selection step between them.

Layer 1 (sensor colony, unsupervised): slides a small window over the input and
grows cells that recognise the local patterns it sees. One cell is born for
every pattern that no existing cell recognises, and the winning cell drifts
toward what it sees. The same cells are reused at every position, so a pattern
is recognised wherever it appears. The input is then described by how strongly
each cell fired inside each *region* (max-pooling). One region covering the
whole input says "did the pattern occur anywhere?"; several regions also keep
a coarse idea of where it occurred.

Selection (death by uselessness): only features whose activation differs
between classes survive ("purity": its presence almost always goes with one
class; "anova": between-class variance over within-class variance).

Layer 2 (decision colony, supervised): the ordinary Colony from colony.py,
working on the short list of surviving features instead of raw input.

Requires numpy.
"""
from collections import Counter

import numpy as np

from colony import Colony


class Sensor:
    """Unsupervised colony of pattern-recognising cells (vectorised)."""

    def __init__(self, r=0.5, novelty=0.5, drift=0.05, max_cells=128):
        self.r, self.novelty, self.drift, self.max_cells = r, novelty, drift, max_cells
        self.C = None
        self.n = 0

    @property
    def centers(self):
        return self.C[:self.n]

    def activations(self, P):
        """(patches x cells) activations for a matrix of patches."""
        C = self.centers
        d2 = (P * P).sum(1)[:, None] - 2 * P @ C.T + (C * C).sum(1)[None, :]
        return np.exp(-np.maximum(d2, 0.0) / (2 * self.r * self.r))

    def fit(self, patches, epochs=2):
        P = np.asarray(patches, dtype=float)
        if self.C is None:
            self.C = np.zeros((self.max_cells, P.shape[1]))
        for _ in range(epochs):
            for p in P:
                if self.n:
                    a = self.activations(p[None, :])[0]
                    j = int(a.argmax())
                    if a[j] >= self.novelty or self.n >= self.max_cells:
                        self.C[j] += self.drift * (p - self.C[j])
                        continue
                self.C[self.n] = p
                self.n += 1
        return self


def patches(seq, w):
    return [seq[i:i + w] for i in range(len(seq) - w + 1)]


class LayeredColony:
    def __init__(self, window=5, min_support=0.03, purity=0.95, seed=0, patcher=None,
                 sensor=None, head=None, present=0.5, max_features=None,
                 selection="purity", regions=None, sensor_images=None):
        """patcher: function turning one input into a list of local patches
        (default: sliding window of `window` over a 1-D sequence).
        regions: list of lists of patch indices to pool over separately
        (default: one region containing every patch).
        max_features: if set, keep only the best features up to this many.
        selection: "purity" or "anova" (see module docstring).
        sensor_images: train the sensor on patches from only this many random
        inputs (default: all). Saves time on big datasets."""
        self.w, self.min_support, self.purity = window, min_support, purity
        self.patcher = patcher or (lambda s: patches(s, window))
        self.regions, self.sensor_images = regions, sensor_images
        self.present, self.max_features, self.selection = present, max_features, selection
        self.sensor = sensor or Sensor()
        self.head = head or Colony(seed=seed)
        self.keep = []
        self.fallback = None

    def _regions(self, n_patches):
        return self.regions or [list(range(n_patches))]

    def pooled(self, seq):
        """Feature vector: cell k in region r is at index k * n_regions + r."""
        P = np.asarray(self.patcher(seq), dtype=float)
        A = self.sensor.activations(P)
        return np.stack([A[idx].max(0) for idx in self._regions(len(P))], axis=1).ravel()

    def fit(self, seqs, labels, epochs=10):
        pool = range(len(seqs))
        if self.sensor_images and self.sensor_images < len(seqs):
            pool = np.random.default_rng(0).choice(len(seqs), self.sensor_images, replace=False)
        self.sensor.fit(np.concatenate([np.asarray(self.patcher(seqs[i]), dtype=float) for i in pool]))
        F = np.array([self.pooled(s) for s in seqs], dtype=np.float32)
        y = np.asarray(labels)
        self.fallback = Counter(labels).most_common(1)[0][0]
        if self.selection == "anova":
            self.keep = self._select_anova(F, y)
        else:
            self.keep = self._select_purity(F, y)
        if self.keep:
            self.head.fit(F[:, self.keep], labels, epochs=epochs)
        return self

    def _select_purity(self, F, y):
        n = len(y)
        scored = []
        for k in range(F.shape[1]):
            present = y[F[:, k] > self.present]
            if len(present) >= max(5, self.min_support * n):
                top = Counter(present.tolist()).most_common(1)[0][1] / len(present)
                if top >= self.purity:
                    scored.append((top, k))
        scored.sort(reverse=True)
        if self.max_features:
            scored = scored[:self.max_features]
        return sorted(k for _, k in scored)

    def _select_anova(self, F, y):
        """Rank features by between-class / within-class variance."""
        mean = F.mean(0)
        between = np.zeros(F.shape[1])
        within = np.zeros(F.shape[1])
        for c in np.unique(y):
            Fc = F[y == c]
            m = Fc.mean(0)
            between += len(Fc) * (m - mean) ** 2
            within += ((Fc - m) ** 2).sum(0)
        order = np.argsort(-(between / (within + 1e-9)))
        return sorted(order[:self.max_features or F.shape[1]].tolist())

    def _features(self, seqs):
        return np.array([self.pooled(s) for s in seqs])[:, self.keep]

    def predict_many(self, seqs):
        if not self.keep:
            return [self.fallback] * len(seqs)
        out = self.head.predict_many(self._features(seqs))
        return [self.fallback if o is None else o for o in out]

    def predict(self, seq):
        return self.predict_many([seq])[0]

    def accuracy(self, seqs, labels):
        return sum(p == y for p, y in zip(self.predict_many(seqs), labels)) / len(labels)

    def discovered(self):
        """Patterns of the surviving sensor cells (one per kept feature's cell)."""
        r = len(self._regions(0)) if self.regions is None else len(self.regions)
        cells = sorted({k // r for k in self.keep})
        return [[round(float(v), 2) for v in self.sensor.centers[k]] for k in cells]
