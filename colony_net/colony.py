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

Standard library only.
"""
import math
import random


class Cell:
    __slots__ = ("c", "r", "y", "e", "hits")

    def __init__(self, c, r, y, e=1.0):
        self.c, self.r, self.y, self.e, self.hits = list(c), r, y, e, 0


def _sqdist(a, b):
    return sum((p - q) ** 2 for p, q in zip(a, b))


class Colony:
    def __init__(self, r0=0.25, r_min=0.02, gain=0.4, pain=0.8, pull=0.05,
                 shrink=0.5, decay=0.85, split_at=6.0, max_cells=400, seed=0):
        self.cells = []
        self.r0, self.r_min = r0, r_min
        self.gain, self.pain, self.pull, self.shrink = gain, pain, pull, shrink
        self.decay, self.split_at, self.max_cells = decay, split_at, max_cells
        self.rng = random.Random(seed)

    # ---- inference --------------------------------------------------------
    def _fire(self, x, floor=0.02):
        out = []
        for cell in self.cells:
            a = math.exp(-_sqdist(x, cell.c) / (2 * cell.r * cell.r))
            if a >= floor:
                out.append((cell, a))
        return out

    def scores(self, x):
        votes = {}
        for cell, a in self._fire(x):
            votes[cell.y] = votes.get(cell.y, 0.0) + a * max(cell.e, 0.1)
        return votes

    def predict(self, x):
        votes = self.scores(x)
        return max(votes, key=votes.get) if votes else None

    # ---- learning ---------------------------------------------------------
    def _birth(self, x, y):
        r = self.r0
        enemies = [cell for cell in self.cells if cell.y != y]
        if enemies:
            d = math.sqrt(min(_sqdist(x, e.c) for e in enemies))
            r = min(r, d * 0.5)
        if len(self.cells) < self.max_cells:
            self.cells.append(Cell(x, max(r, self.r_min), y))

    def learn(self, x, y):
        fired = self._fire(x)
        own_best = 0.0
        for cell, a in fired:
            cell.hits += 1
            if cell.y == y:
                own_best = max(own_best, a)
                cell.e += self.gain * a
                cell.c = [p + self.pull * a * (q - p) for p, q in zip(cell.c, x)]
            else:
                cell.e -= self.pain * a
                cell.r = max(self.r_min, cell.r * (1 - self.shrink * a))
        votes = {}
        for cell, a in fired:
            votes[cell.y] = votes.get(cell.y, 0.0) + a * max(cell.e, 0.1)
        wrong = (max(votes, key=votes.get) if votes else None) != y
        if wrong or own_best < 0.3:
            self._birth(x, y)

    def end_epoch(self):
        """Metabolism: only cells that were in play this epoch age."""
        survivors = []
        for cell in self.cells:
            if cell.hits:
                cell.e *= self.decay
                if cell.e < 0:
                    cell.hits = 0
                    continue  # death
            cell.hits = 0
            survivors.append(cell)
        self.cells = survivors
        for cell in list(self.cells):  # mitosis
            if cell.e > self.split_at and len(self.cells) < self.max_cells:
                cell.e /= 2
                cell.r = max(self.r_min, cell.r * 0.7)
                twin = Cell(cell.c, cell.r, cell.y, cell.e)
                for k in range(len(cell.c)):
                    jitter = self.rng.gauss(0, cell.r * 0.5)
                    cell.c[k] += jitter
                    twin.c[k] -= jitter
                self.cells.append(twin)

    def fit(self, X, Y, epochs=15, log=None):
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
        return sum(self.predict(x) == y for x, y in zip(X, Y)) / len(X)
