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

Decision rule: with vote_k=None every cell that fires votes (fine for small
problems). With vote_k=1 only the strongest cell decides, which works much
better on bigger problems (crowds of cells no longer drown out the closest one).

Options that reduce forgetting when new classes arrive later (all off by default):
  protect=True            a cell that has ever fired on its own class cannot die
  decision_power=p        with vote_k=1, rank cells by distance / radius**p instead of
                          distance / radius (p=0.5 stops big new cells beating small old ones)
  fit(..., rehearse=m)    while learning new classes, mix in pretend samples drawn from the
                          colony's own cells so old territory stays contested
  spacing=f               a newborn cell's radius is capped at f x the typical spacing between the
                          class's own samples (spacing_source='samples': a ring of its last 40
                          samples; 'cells': spacing between its own cell centers, no samples kept).
                          Stops a class learned while alone from getting a few huge cells.
  exemplars=m             keep m real samples per class (random, kept after the class is learned) and mix
                          them into every later fit() (exemplar_rep copies per epoch): old classes keep
                          meeting REAL samples instead of pretend ones drawn from degraded cells
  fit(..., max_new_cells=b)  at most b cells may be added (births + mitosis) while fitting that batch
                          (e.g. per task). Without it a new class floods the colony with thousands of
                          small cells that eat old territory; a budget per task stops that.
  geometric_shrink=rho    an enemy hit sets radius <= rho * distance to the enemy sample,
                          so repeated hits do not keep shrinking a cell, and the cell is
                          only charged energy when its radius actually retreated

Cells are stored in numpy arrays, so each sample is compared with all cells at
once. Requires numpy.
"""
import os
import random
from collections import namedtuple

import numpy as np


CellView = namedtuple("CellView", "c r y e")


def npz_path(path, add=False):
    """Path used for a saved model. With add=True, append '.npz' if the name lacks it
    (what np.savez does by itself); without add, a path that only exists as name + '.npz'
    resolves to that file, so save('model') then load('model') works."""
    path = os.fspath(path)
    if add:
        return path if path.endswith(".npz") else path + ".npz"
    if not os.path.exists(path):
        alt = path + ".npz"
        if os.path.exists(alt):
            return alt
    return path


def _kmeans(X, k, iters=8, seed=0):
    rng = np.random.default_rng(seed)
    G = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        d2 = (X * X).sum(1)[:, None] - 2 * X @ G.T + (G * G).sum(1)[None, :]
        owner = d2.argmin(1)
        for g in range(k):
            members = X[owner == g]
            if len(members):
                G[g] = members.mean(0)
    d2 = (X * X).sum(1)[:, None] - 2 * X @ G.T + (G * G).sum(1)[None, :]
    return G, d2.argmin(1)


class Colony:
    def __init__(self, r0=0.25, r_min=0.02, gain=0.4, pain=0.8, pull=0.05,
                 shrink=0.5, decay=0.85, split_at=6.0, max_cells=400, seed=0,
                 vote_k=None, route=False, probe=5, route_min=1500,
                 protect=False, decision_power=1.0, geometric_shrink=None,
                 spacing=None, spacing_source='samples', spacing_k=40, spacing_min_cells=30,
                 exemplars=0, exemplar_rep=1, quota=False, quota_gate=1.0):
        self.quota, self.quota_gate = quota, quota_gate
        self.r0, self.r_min = r0, r_min
        self.gain, self.pain, self.pull, self.shrink = gain, pain, pull, shrink
        self.decay, self.split_at, self.max_cells = decay, split_at, max_cells
        self.vote_k = vote_k
        self.protect, self.decision_power, self.geometric_shrink = protect, decision_power, geometric_shrink
        self.spacing, self.spacing_source, self.spacing_k = spacing, spacing_source, spacing_k
        self.spacing_min_cells = spacing_min_cells
        self.exemplars, self.exemplar_rep = exemplars, exemplar_rep
        self._mem = {}         # class -> stored real exemplars (exemplars>0)
        self._seen = {}        # class -> ring of its most recent real samples (spacing_source='samples')
        self._grad = set()     # classes (spacing_source='auto') that no longer need a ring
        self._cell_gap = {}    # class -> (births at last estimate, estimated spacing) (spacing_source='cells')
        self.route, self.probe, self.route_min = route, probe, route_min  # fast training (see learn)
        self._G = None
        self.rng = random.Random(seed)
        self.n = 0
        self.C = self.R = self.Y = self.E = self.H = self.N2 = self.P = None

    # ---- storage ----------------------------------------------------------
    def _alloc(self, dim):
        cap = self.max_cells + 1
        self.C = np.zeros((cap, dim))
        self.R = np.ones(cap)
        self.Y = np.zeros(cap, dtype=np.int64)
        self.E = np.zeros(cap)
        self.H = np.zeros(cap, dtype=np.int64)
        self.N2 = np.zeros(cap)  # cached squared length of each center
        self.P = np.zeros(cap, dtype=bool)  # has this cell ever fired on its own class?

    def _add(self, c, r, y, e=1.0):
        i = self.n
        self.C[i], self.R[i], self.Y[i], self.E[i], self.H[i] = c, r, y, e, 0
        self.N2[i] = float(self.C[i] @ self.C[i])
        self.P[i] = False
        self.n += 1

    @property
    def cells(self):
        """Read-only snapshot of the cells (for inspection and tests)."""
        return [CellView(self.C[i].copy(), float(self.R[i]), int(self.Y[i]), float(self.E[i]))
                for i in range(self.n)]

    # ---- inference --------------------------------------------------------
    def _dist2(self, X):
        C = self.C[:self.n]
        return np.maximum((X * X).sum(1)[:, None] - 2 * X @ C.T + self.N2[:self.n][None, :], 0.0)

    def _activations(self, X):
        """Matrix (samples x cells) of how strongly each cell fires."""
        R = self.R[:self.n]
        return np.exp(-self._dist2(X) / (2 * R * R)[None, :])

    def predict_many(self, X, floor=0.02):
        """Predicted class for each row of X (None if vote_k is None and no cell fires)."""
        X = np.asarray(X, dtype=float)
        if self.n == 0:
            return [None] * len(X)
        out = []
        for i in range(0, len(X), 1000):
            part = X[i:i + 1000]
            if self.vote_k == 1 and self.decision_power != 1.0:
                score = np.sqrt(self._dist2(part)) / self.R[:self.n] ** self.decision_power
                out += [int(v) for v in self.Y[:self.n][score.argmin(1)]]
            else:
                out += self._decide(self._activations(part), floor)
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
        onehot = np.zeros((self.n, len(classes)))
        onehot[np.arange(self.n), np.searchsorted(classes, Yc)] = 1.0    # class sums as one product
        S = W @ onehot
        fired = (A > 0).any(1)
        best = classes[S.argmax(1)]
        return [int(b) if f else None for b, f in zip(best, fired)]

    def predict(self, x):
        return self.predict_many([x])[0]

    # ---- learning ---------------------------------------------------------
    def _birth(self, x, y, cand=None):
        r = self.r0
        n = self.n
        rows = np.arange(n) if cand is None else cand
        enemy = self.Y[rows] != y
        if enemy.any():
            d2 = self.N2[rows] - 2 * (self.C[rows] @ x) + x @ x
            r = min(r, float(np.sqrt(max(d2[enemy].min(), 0.0))) * 0.5)
        if self.spacing is not None:
            r = min(r, self._spacing_cap(y))
        if n < self.max_cells:
            self._add(x, max(r, self.r_min), y)

    def _remember(self, x, y):
        if int(y) in self._grad:
            return
        ring = self._seen.setdefault(int(y), [])
        ring.append(x.copy())
        if len(ring) > self.spacing_k:
            ring.pop(0)

    def _spacing_cap(self, y):
        """spacing x the median nearest-neighbour distance within the class (infinite
        until the class has 6 samples or cells to measure)."""
        use_ring = self.spacing_source == 'samples'
        if self.spacing_source == 'auto':       # a class measures itself from its cells once it has enough of them
            use_ring = int((self.Y[:self.n] == y).sum()) < self.spacing_min_cells
            if not use_ring:
                self._seen.pop(int(y), None)    # the ring of raw samples is no longer needed
                self._grad.add(int(y))
        if use_ring:
            pts = np.array(self._seen.get(int(y), []))
        else:
            mine = np.nonzero(self.Y[:self.n] == y)[0]
            done, gap = self._cell_gap.get(int(y), (-99, np.inf))
            if len(mine) < 6:
                return np.inf
            if len(mine) - done < 10:           # re-measure only every 10 new cells
                return gap
            pts = self.C[mine[-200:]]
        if len(pts) < 6:
            return np.inf
        sq = (pts * pts).sum(1)
        d2 = np.maximum(sq[:, None] - 2 * pts @ pts.T + sq[None, :], 0.0)
        np.fill_diagonal(d2, np.inf)
        gap = self.spacing * float(np.median(np.sqrt(d2.min(1))))
        if not use_ring:
            self._cell_gap[int(y)] = (len(mine), gap)
        return gap

    # ---- fast training: compare a sample only with nearby cells -------------
    def _build_index(self):
        n = self.n
        k = max(1, int(round(np.sqrt(n))))
        G, owner = _kmeans(self.C[:n], k, iters=5)
        self._order = np.argsort(owner, kind="stable")
        counts = np.bincount(owner, minlength=k)
        self._start = np.concatenate([[0], np.cumsum(counts)])
        self._G, self._G2, self._built = G, (G * G).sum(1), n

    def _candidates(self, x):
        """Cells worth comparing with x: those in its nearest regions, plus every
        cell born since the index was built. None means "all cells"."""
        if not self.route or self.n < self.route_min:
            return None
        if self._G is None or self.n - self._built > max(500, 0.25 * self._built):
            self._build_index()
        p = min(self.probe, len(self._G))
        near = np.argpartition(self._G2 - 2 * (self._G @ x), p - 1)[:p]
        parts = [self._order[self._start[g]:self._start[g + 1]] for g in near]
        parts.append(np.arange(self._built, self.n))
        return np.concatenate(parts)

    # ---- quota placement: online k-means inside the colony (opt-in, quota=True) ----
    # max_cells is split equally between the classes seen so far. A sample is absorbed by its
    # nearest same-class cell (centre moves 1/count, E = count, R = rms spread of absorbed samples)
    # or, if that costs more than merging the class's closest pair of cells (Ward cost, times
    # quota_gate), the closest pair is merged and the sample becomes a new cell. When a class
    # arrives, every class above the new quota merges its closest pairs down to it.
    def _merge_closest(self, idx):
        """Merge the cheapest (Ward cost) pair among cells idx; returns the surviving row."""
        Cm, Em = self.C[idx], self.E[idx]
        sq = (Cm * Cm).sum(1)
        cost = np.maximum(sq[:, None] - 2 * Cm @ Cm.T + sq[None], 0) * (Em[:, None] * Em[None] / (Em[:, None] + Em[None]))
        np.fill_diagonal(cost, np.inf)
        return self._merge_pair(idx, cost)

    def _merge_pair(self, idx, cost):
        a, b = np.unravel_index(int(cost.argmin()), cost.shape)
        i, j = idx[a], idx[b]
        ni, nj = self.E[i], self.E[j]
        c = (ni * self.C[i] + nj * self.C[j]) / (ni + nj)
        v = (ni * (self.R[i] ** 2 + ((self.C[i] - c) ** 2).sum()) + nj * (self.R[j] ** 2 + ((self.C[j] - c) ** 2).sum())) / (ni + nj)
        self.C[i], self.E[i], self.R[i] = c, ni + nj, max(np.sqrt(v), self.r_min)
        self.N2[i] = float(c @ c)
        last = self.n - 1                      # delete row j by moving the last row into it
        if j != last:
            for arr in (self.C, self.R, self.Y, self.E, self.N2, self.P):
                arr[j] = arr[last]
        self.n -= 1
        return i if i != last else j

    def _learn_quota(self, x, y):
        if self.C is None:
            self._alloc(len(x))
        known = set(int(v) for v in self.Y[:self.n])
        if y not in known:                     # new class: shrink the others to the new equal quota
            q = max(1, self.max_cells // (len(known) + 1))
            for c in known:
                idx = np.nonzero(self.Y[:self.n] == c)[0]
                while len(idx) > q:
                    self._merge_closest(idx)
                    idx = np.nonzero(self.Y[:self.n] == c)[0]
            known.add(int(y))
        q = max(1, self.max_cells // len(known))
        mine = np.nonzero(self.Y[:self.n] == y)[0]
        if len(mine) < q and self.n < self.max_cells:
            return self._add(x, self.r_min, y, e=1.0)
        Cm, Em = self.C[mine], self.E[mine]
        d2 = ((Cm - x) ** 2).sum(1)
        a = int(d2.argmin())
        if len(mine) > 1:
            sq = (Cm * Cm).sum(1)
            cost = np.maximum(sq[:, None] - 2 * Cm @ Cm.T + sq[None], 0) * (Em[:, None] * Em[None] / (Em[:, None] + Em[None]))
            np.fill_diagonal(cost, np.inf)
            if Em[a] / (Em[a] + 1) * d2[a] > self.quota_gate * cost.min():
                self._merge_pair(mine, cost)
                return self._add(x, self.r_min, y, e=1.0)
        i, n1 = mine[a], self.E[mine[a]] + 1
        self.R[i] = max(np.sqrt((self.E[i] * self.R[i] ** 2 + d2[a] * self.E[i] / n1) / n1), self.r_min)
        self.C[i] += (x - self.C[i]) / n1
        self.E[i] = n1
        self.N2[i] = float(self.C[i] @ self.C[i])

    def learn(self, x, y, _real=True):
        x = np.asarray(x, dtype=float)
        if self.quota:
            return self._learn_quota(x, int(y))
        if self.spacing is not None and self.spacing_source in ('samples', 'auto') and _real:
            self._remember(x, y)
        if self.C is None:
            self._alloc(len(x))
        own_best = 0.0
        wrong = True
        cand = self._candidates(x) if self.n else None
        if self.n:
            if cand is None:
                a = self._activations(x[None, :])[0]
                idx = np.nonzero(a >= 0.02)[0]
                af = a[idx]
            else:
                d2 = self.N2[cand] - 2 * (self.C[cand] @ x) + x @ x
                ac = np.exp(-np.maximum(d2, 0.0) / (2 * self.R[cand] ** 2))
                keep = ac >= 0.02
                idx, af = cand[keep], ac[keep]
            if len(idx):
                self.H[idx] += 1
                own = self.Y[idx] == y
                io, ao = idx[own], af[own]
                ie, ae = idx[~own], af[~own]
                if len(io):
                    own_best = float(ao.max())
                    self.P[io] = True
                    self.E[io] += self.gain * ao
                    self.C[io] += (self.pull * ao)[:, None] * (x - self.C[io])
                    self.N2[io] = (self.C[io] ** 2).sum(1)
                if len(ie) and self.geometric_shrink is None:
                    self.E[ie] -= self.pain * ae
                    self.R[ie] = np.maximum(self.r_min, self.R[ie] * (1 - self.shrink * ae))
                elif len(ie):
                    dist = np.sqrt(np.maximum(self.N2[ie] - 2 * (self.C[ie] @ x) + x @ x, 0.0))
                    old = self.R[ie]
                    new = np.maximum(self.r_min, np.minimum(old, self.geometric_shrink * dist))
                    self.R[ie] = new
                    self.E[ie] -= self.pain * ae * (new < old - 1e-12)   # charged only if it retreated
                if self.vote_k:
                    top = np.argsort(-af)[:self.vote_k]
                    w, labs = af[top], self.Y[idx][top]
                else:
                    w, labs = af * np.maximum(self.E[idx], 0.1), self.Y[idx]
                classes = np.unique(labs)
                votes = [w[labs == c].sum() for c in classes]
                wrong = classes[int(np.argmax(votes))] != y
        if wrong or own_best < 0.3:
            self._birth(x, y, cand)

    def end_epoch(self):
        """Metabolism: only cells that were in play this epoch age."""
        n = self.n
        if self.quota:
            return
        played = self.H[:n] > 0
        self.E[:n][played] *= self.decay
        dying = played & (self.E[:n] < 0)
        if self.protect:
            dying &= ~self.P[:n]
        alive = ~dying
        k = int(alive.sum())
        for arr in (self.C, self.R, self.Y, self.E, self.N2, self.P):
            arr[:k] = arr[:n][alive]
        self.H[:] = 0
        self.n = k
        self._G = None   # cells moved around: the routing index is stale
        for i in range(k):  # mitosis
            if self.E[i] > self.split_at and self.n < self.max_cells:
                self.E[i] /= 2
                self.R[i] = max(self.r_min, self.R[i] * 0.7)
                jitter = np.array([self.rng.gauss(0, self.R[i] * 0.5) for _ in range(self.C.shape[1])])
                twin = self.C[i] - jitter
                self.C[i] += jitter
                self.N2[i] = float(self.C[i] @ self.C[i])
                self._add(twin, self.R[i], self.Y[i], self.E[i])
                self.P[self.n - 1] = self.P[i]

    def _neighbours(self, C0, Y0, k):
        """For every old cell, its k nearest cells of the same class (itself if alone)."""
        n = len(C0)
        k = min(k, max(n - 1, 1))
        sq = (C0 * C0).sum(1)
        out = np.tile(np.arange(n)[:, None], (1, k))
        for i in range(0, n, 500):
            D = sq[i:i + 500, None] - 2 * C0[i:i + 500] @ C0.T + sq[None, :]
            D[Y0[i:i + 500, None] != Y0[None, :]] = np.inf
            D[np.arange(len(D)), np.arange(i, i + len(D))] = np.inf
            near = np.argpartition(D, min(k, n - 1) - 1, axis=1)[:, :k] if n > 1 else out[i:i + 500]
            ok = np.isfinite(np.take_along_axis(D, near, 1))
            out[i:i + 500] = np.where(ok, near, np.arange(i, i + len(D))[:, None])
        return out

    def fit(self, X, Y, epochs=15, log=None, rehearse=0.0, rehearse_scale=1.0,
            rehearse_mix=0.0, mix_k=3, max_new_cells=None):
        """Learn from (X, Y). With rehearse > 0 the colony also dreams: before each
        epoch it draws rehearse * len(X) pretend samples from the cells it already
        has (a cell's center plus noise about rehearse_scale radii wide, labelled with
        the cell's class) and mixes them in, so old territory stays contested while
        new classes arrive. rehearse_mix=p makes a fraction p of the pretend samples
        interpolations instead: a random point on the segment between an old cell and
        one of its mix_k nearest cells of the same class, which fills the gaps between
        cells with plausible samples."""
        X = np.asarray(X, dtype=float)
        Y = list(Y)
        if max_new_cells is not None or self.exemplars:
            if self.C is None:
                self._alloc(X.shape[1])         # allocate with the full max_cells before limiting
        cap = self.max_cells
        if max_new_cells is not None:
            self.max_cells = min(cap, self.n + max_new_cells)
        try:
            return self._fit(X, Y, epochs, log, rehearse, rehearse_scale, rehearse_mix, mix_k)
        finally:
            self.max_cells = cap

    def _fit(self, X, Y, epochs, log, rehearse, rehearse_scale, rehearse_mix, mix_k):
        Xnew, Ynew = X, np.asarray(Y)
        if self._mem:
            ex = np.vstack(list(self._mem.values()))
            ey = np.concatenate([[c] * len(v) for c, v in self._mem.items()])
            X = np.vstack([X] + [ex] * self.exemplar_rep)
            Y = list(Y) + [int(c) for c in ey] * self.exemplar_rep
        old = nb = None
        if rehearse > 0 and self.n:
            old = (self.C[:self.n].copy(), self.R[:self.n].copy(), self.Y[:self.n].copy())
            if rehearse_mix > 0:
                nb = self._neighbours(old[0], old[2], mix_k)
        dim = X.shape[1]
        order = list(range(len(X)))     # shuffled in place across epochs (keeps old runs reproducible)
        for ep in range(epochs):
            Xe, Ye = X, Y
            if old is not None:
                m = int(rehearse * len(X))
                pick = np.random.default_rng(self.rng.randrange(2 ** 31)).integers(0, len(old[0]), m)
                noise = np.random.default_rng(self.rng.randrange(2 ** 31)).normal(size=(m, dim))
                P = old[0][pick] + noise * (old[1][pick] * rehearse_scale / np.sqrt(dim))[:, None]
                if nb is not None:
                    g = np.random.default_rng(self.rng.randrange(2 ** 31))
                    use = g.random(m) < rehearse_mix
                    other = nb[pick, g.integers(0, nb.shape[1], m)]
                    t = g.random(m)[:, None]
                    seg = old[0][pick] + t * (old[0][other] - old[0][pick])
                    P[use] = (seg + noise * (old[1][pick] * 0.5 / np.sqrt(dim))[:, None])[use]
                Xe = np.vstack([X, P])
                Ye = Y + [int(v) for v in old[2][pick]]
                order = list(range(len(Xe)))
            self.rng.shuffle(order)
            for i in order:
                self.learn(Xe[i], Ye[i], _real=i < len(X))
            self.end_epoch()
            if log:
                log(ep, self)
        if self.exemplars:
            g = np.random.default_rng(self.rng.randrange(2 ** 31))
            for c in np.unique(Ynew):
                if int(c) not in self._mem:
                    Xc = Xnew[Ynew == c]
                    self._mem[int(c)] = Xc[g.permutation(len(Xc))[:self.exemplars]].copy()
        return self

    def accuracy(self, X, Y):
        return sum(p == y for p, y in zip(self.predict_many(X), Y)) / len(Y)
