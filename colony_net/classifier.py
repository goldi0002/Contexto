"""ColonyClassifier: the colony as a small, easy-to-use incremental classifier.

    clf = ColonyClassifier()
    clf.partial_fit(X1, y1)            # learn some classes
    clf.partial_fit(X2, y2)            # later: learn new classes; old ones are kept
    clf.predict(X)                     # labels (any hashable labels, not only 0..k)
    clf.explain(x)                     # which cell decided, how far, how big
    clf.memory()                       # cells, numbers stored, raw samples kept
    clf.save("model.npz"); ColonyClassifier.load("model.npz")

Inputs are plain feature vectors (rows of numbers). Defaults are the recipe measured in
the README: strongest cell decides, protected cells, large cells win less, a spacing cap
(keeps a ring of the last 40 samples per class), and an optional cap on new cells per call.
Radii are set automatically from the spread of the first samples, so the features only
need to be on one consistent scale (for example unit length after cosine normalisation).
"""
import json

import numpy as np

from colony import Colony, npz_path


# every Colony constructor option, so a loaded model behaves exactly like the saved one
COLONY_FIELDS = ("r0", "r_min", "gain", "pain", "pull", "shrink", "decay", "split_at", "max_cells",
                 "vote_k", "route", "probe", "route_min", "protect", "decision_power",
                 "geometric_shrink", "spacing", "spacing_source", "spacing_k", "spacing_min_cells",
                 "exemplars", "exemplar_rep", "quota", "quota_gate")


def _jsonable(v):
    return v.item() if isinstance(v, np.generic) else v


class ColonyClassifier:
    def __init__(self, max_cells=5000, radius_factor=0.5, epochs=2, budget=None, budget_frac=None,
                 exemplars=0, normalize=False, seed=0, **colony_options):
        """budget: at most this many new cells per partial_fit call; budget_frac: same, as a fraction
        of that call's batch size. exemplars: real samples kept per class and replayed later.
        normalize=True scales every sample to unit length (cosine geometry)."""
        self.max_cells, self.radius_factor, self.epochs = max_cells, radius_factor, epochs
        self.budget, self.budget_frac, self.exemplars = budget, budget_frac, exemplars
        self.normalize, self.seed, self.opts = normalize, seed, colony_options
        self.colony = None
        self.classes_ = []

    # ---- helpers ----
    def _x(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if self.normalize:
            X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        return X

    def _make(self, X):
        rng = np.random.default_rng(self.seed)
        first = X[rng.permutation(len(X))[:30]]
        d = np.sqrt(np.maximum(((first[:, None] - first[None]) ** 2).sum(-1), 0))
        med = float(np.median(d[np.triu_indices(len(first), 1)])) if len(first) > 1 else 1.0
        r0 = self.radius_factor * med
        kw = dict(r0=r0, r_min=0.12 * r0, max_cells=self.max_cells, seed=self.seed,
                  exemplars=self.exemplars, vote_k=1, protect=True, decision_power=0.5,
                  spacing=0.5, spacing_source='auto', route=True)
        kw.update(self.opts)                    # explicit options win, r0/r_min included
        return Colony(**kw)

    # ---- learning ----
    def partial_fit(self, X, y):
        """Learn from a batch. New labels are allowed at any time."""
        X, y = self._x(X), list(y)
        for label in y:
            if label not in self.classes_:
                self.classes_.append(label)
        if self.colony is None:
            self.colony = self._make(X)
        b = self.budget
        if b is None and self.budget_frac is not None:
            b = max(1, int(round(self.budget_frac * len(X))))
        ids = [self.classes_.index(label) for label in y]
        self.colony.fit(X, ids, epochs=self.epochs, max_new_cells=b)
        return self

    def fit(self, X, y):
        """Forget everything and learn from this batch."""
        self.colony, self.classes_ = None, []
        return self.partial_fit(X, y)

    # ---- using it ----
    def predict(self, X):
        X = self._x(X)
        ids = self.colony.predict_many(X)
        missing = [k for k, i in enumerate(ids) if i is None]
        if missing:                             # vote_k=None and no cell fires: the nearest cell decides
            c = self.colony
            score = np.sqrt(c._dist2(X[missing])) / c.R[:c.n] ** c.decision_power
            for k, near in zip(missing, c.Y[:c.n][score.argmin(1)]):
                ids[k] = int(near)
        return [self.classes_[i] for i in ids]

    def score(self, X, y):
        return float(np.mean([p == t for p, t in zip(self.predict(X), y)]))

    def explain(self, x):
        """Which cell decided for one sample: its class, distance, radius, energy and index."""
        c, x = self.colony, self._x(x)
        dist = np.sqrt(c._dist2(x))[0]
        score = dist / c.R[:c.n] ** c.decision_power
        i = int(score.argmin())
        return dict(label=self.classes_[int(c.Y[i])], cell=i, distance=float(dist[i]),
                    radius=float(c.R[i]), energy=float(c.E[i]))

    def memory(self):
        c = self.colony
        dim = c.C.shape[1]
        return dict(cells=int(c.n), numbers_in_cells=int(c.n * (dim + 1)),
                    raw_samples=int(sum(len(v) for v in c._seen.values()) + sum(len(v) for v in c._mem.values())))

    # ---- saving ----
    def save(self, path):
        c = self.colony
        seen = {f"seen_{k}": np.asarray(v) for k, v in c._seen.items()}
        mem = {f"mem_{k}": np.asarray(v) for k, v in c._mem.items()}
        config = dict(max_cells=self.max_cells, radius_factor=self.radius_factor, epochs=self.epochs,
                      budget=self.budget, budget_frac=self.budget_frac, exemplars=self.exemplars,
                      normalize=self.normalize, seed=self.seed)
        colony = {name: getattr(c, name) for name in COLONY_FIELDS}
        gaps = {str(k): list(v) for k, v in c._cell_gap.items()}
        np.savez(npz_path(path, add=True), C=c.C[:c.n], R=c.R[:c.n], Y=c.Y[:c.n], E=c.E[:c.n], P=c.P[:c.n], H=c.H[:c.n],
                 classes=np.array(self.classes_, dtype=object), r0=c.r0, r_min=c.r_min,
                 normalize=self.normalize, max_cells=self.max_cells, epochs=self.epochs, seed=self.seed,
                 config=np.array(json.dumps(config, default=_jsonable)),
                 opts=np.array(json.dumps(self.opts, default=_jsonable)),
                 colony=np.array(json.dumps(colony, default=_jsonable)),
                 grad=np.array(sorted(c._grad), dtype=np.int64),
                 cell_gap=np.array(json.dumps(gaps, default=_jsonable)),
                 **seen, **mem)

    @classmethod
    def load(cls, path):
        z = np.load(npz_path(path), allow_pickle=True)
        if "config" in z.files:                 # the options this model was trained with
            self = cls(**json.loads(str(z["config"])), **json.loads(str(z["opts"])))
            c = Colony(seed=self.seed, **json.loads(str(z["colony"])))
        else:                                   # saved before the options were stored: the old defaults
            self = cls(max_cells=int(z["max_cells"]), epochs=int(z["epochs"]), normalize=bool(z["normalize"]),
                       seed=int(z["seed"]))
            c = Colony(r0=float(z["r0"]), r_min=float(z["r_min"]), max_cells=self.max_cells, vote_k=1, protect=True,
                       decision_power=0.5, spacing=0.5, spacing_source='auto', route=True, seed=self.seed)
        self.classes_ = list(z["classes"])
        n, dim = len(z["C"]), z["C"].shape[1]
        c.max_cells = max(c.max_cells, n)        # never allocate fewer rows than the model has cells
        c._alloc(dim)
        for name in ("C", "R", "Y", "E", "P", "H"):
            getattr(c, name)[:n] = z[name]
        c.N2[:n] = (c.C[:n] ** 2).sum(1)
        c.n = n
        for key in z.files:
            if key.startswith("seen_"):
                c._seen[int(key[5:])] = list(z[key])
            elif key.startswith("mem_"):
                c._mem[int(key[4:])] = z[key]
        if "grad" in z.files:
            c._grad = {int(v) for v in z["grad"]}
        if "cell_gap" in z.files:
            c._cell_gap = {int(k): (int(a), float(b)) for k, (a, b) in json.loads(str(z["cell_gap"])).items()}
        self.colony = c
        return self
