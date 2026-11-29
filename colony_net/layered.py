"""Layered colony: two stacked colonies with a selection step between them.

Layer 1 (sensor colony, unsupervised): slides a small window over a sequence
and grows cells that recognise the local patterns it sees. One cell is born for
every pattern that no existing cell recognises, and the winning cell drifts
toward what it sees. The same cells are reused at every position, so a pattern
is recognised wherever it appears. A sequence is described by how strongly
each cell fired anywhere in it ("did pattern k occur?").

Selection (death by uselessness): a sensor cell survives only if it is common
enough to matter and its presence almost always goes with a single class.
Cells that fire equally in every class are noise and die.

Layer 2 (decision colony, supervised): the ordinary Colony from colony.py,
now working on the short list of surviving features instead of raw input.

Standard library only.
"""
import math
from collections import Counter

from colony import Cell, Colony, _sqdist


class Sensor:
    def __init__(self, r=0.5, novelty=0.5, drift=0.05, max_cells=128):
        self.cells, self.r, self.novelty = [], r, novelty
        self.drift, self.max_cells = drift, max_cells

    def _act(self, cell, p):
        return math.exp(-_sqdist(p, cell.c) / (2 * self.r * self.r))

    def fit(self, patches, epochs=2):
        for _ in range(epochs):
            for p in patches:
                best, ba = None, 0.0
                for cell in self.cells:
                    a = self._act(cell, p)
                    if a > ba:
                        best, ba = cell, a
                if best is None or (ba < self.novelty and len(self.cells) < self.max_cells):
                    self.cells.append(Cell(p, self.r, -1))
                else:
                    best.c = [x + self.drift * (q - x) for x, q in zip(best.c, p)]
        return self


def patches(seq, w):
    return [seq[i:i + w] for i in range(len(seq) - w + 1)]


class LayeredColony:
    def __init__(self, window=5, min_support=0.03, purity=0.95, seed=0, patcher=None,
                 sensor=None, head=None, present=0.5, max_features=None, selection="purity"):
        """patcher: function turning one input into a list of local patches
        (default: sliding window of `window` over a 1-D sequence).
        max_features: if set, keep only the best cells up to this many.
        selection: "purity" (presence goes with one class) or "anova" (activation
        differs between classes; works when every pattern appears in every class)."""
        self.w, self.min_support, self.purity = window, min_support, purity
        self.patcher = patcher or (lambda s: patches(s, window))
        self.present, self.max_features, self.selection = present, max_features, selection
        self.sensor = sensor or Sensor()
        self.head = head or Colony(seed=seed)
        self.keep = []
        self.fallback = None

    def pooled(self, seq):
        ps = self.patcher(seq)
        return [max(self.sensor._act(c, p) for p in ps) for c in self.sensor.cells]

    def fit(self, seqs, labels, epochs=10):
        self.sensor.fit([p for s in seqs for p in self.patcher(s)])
        F = [self.pooled(s) for s in seqs]
        n = len(seqs)
        self.fallback = Counter(labels).most_common(1)[0][0]
        if self.selection == "anova":
            self._select_anova(F, labels)
            return self._fit_head(F, labels, epochs)
        scored = []
        for k in range(len(self.sensor.cells)):
            present = [y for f, y in zip(F, labels) if f[k] > self.present]
            if len(present) >= max(5, self.min_support * n):
                top = Counter(present).most_common(1)[0][1] / len(present)
                if top >= self.purity:
                    scored.append((top, k))
        scored.sort(reverse=True)
        if self.max_features:
            scored = scored[:self.max_features]
        self.keep = sorted(k for _, k in scored)
        return self._fit_head(F, labels, epochs)

    def _select_anova(self, F, labels):
        """Rank cells by between-class / within-class variance of their activation."""
        classes = sorted(set(labels))
        ranked = []
        for k in range(len(self.sensor.cells)):
            col = [f[k] for f in F]
            mean = sum(col) / len(col)
            between = within = 0.0
            for c in classes:
                v = [x for x, y in zip(col, labels) if y == c]
                m = sum(v) / len(v)
                between += len(v) * (m - mean) ** 2
                within += sum((x - m) ** 2 for x in v)
            ranked.append((between / (within + 1e-9), k))
        ranked.sort(reverse=True)
        self.keep = sorted(k for _, k in ranked[:self.max_features or len(ranked)])

    def _fit_head(self, F, labels, epochs):
        if self.keep:
            self.head.fit([[f[k] for k in self.keep] for f in F], labels, epochs=epochs)
        return self

    def predict(self, seq):
        if not self.keep:
            return self.fallback
        f = self.pooled(seq)
        out = self.head.predict([f[k] for k in self.keep])
        return self.fallback if out is None else out

    def accuracy(self, seqs, labels):
        return sum(self.predict(s) == y for s, y in zip(seqs, labels)) / len(seqs)

    def discovered(self):
        """The patterns of the surviving sensor cells, rounded to bits."""
        return [[round(v, 2) for v in self.sensor.cells[k].c] for k in self.keep]
