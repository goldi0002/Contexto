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
    def __init__(self, window=5, min_support=0.03, purity=0.95, seed=0):
        self.w, self.min_support, self.purity = window, min_support, purity
        self.sensor = Sensor()
        self.head = Colony(seed=seed)
        self.keep = []
        self.fallback = None

    def pooled(self, seq):
        ps = patches(seq, self.w)
        return [max(self.sensor._act(c, p) for p in ps) for c in self.sensor.cells]

    def fit(self, seqs, labels, epochs=10):
        self.sensor.fit([p for s in seqs for p in patches(s, self.w)])
        F = [self.pooled(s) for s in seqs]
        n = len(seqs)
        self.fallback = Counter(labels).most_common(1)[0][0]
        for k in range(len(self.sensor.cells)):
            present = [y for f, y in zip(F, labels) if f[k] > 0.5]
            if len(present) >= max(5, self.min_support * n):
                top = Counter(present).most_common(1)[0][1] / len(present)
                if top >= self.purity:
                    self.keep.append(k)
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
