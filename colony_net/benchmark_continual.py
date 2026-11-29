"""Forgetting-reduction options for the colony, on real sensor data.

For each option set and dataset (10 random seeds, 100-109, not used for tuning):
  later    accuracy on the first half of the classes after learning ONLY the other
           half (judged among all classes)
  together the same model trained on all classes at once (the ceiling for 'later')
  stream   accuracy over a test-then-train stream
Higher is better everywhere; the goal is to raise 'later' without lowering the others.

    python3 benchmark_continual.py
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import sensors
from colony import Colony

SEEDS = range(100, 110)
CONFIGS = {
    "baseline": {},
    "protect": dict(protect=True),
    "protect + power0.5": dict(protect=True, decision_power=0.5),
    "protect + geometric0.5": dict(protect=True, geometric_shrink=0.5),
    "protect + power + geometric": dict(protect=True, decision_power=0.5, geometric_shrink=0.5),
}


def make(X0, cap=3000, **kw):
    s = X0[:30]
    d = np.sqrt(((s[:, None] - s[None]) ** 2).sum(2))
    med = float(np.median(d[d > 0]))
    return Colony(r0=0.5 * med, r_min=0.06 * med, max_cells=cap, vote_k=1, **kw)


def run(args):
    name, cname, seeds = args
    kw = CONFIGS[cname]
    X, Y, _ = sensors.load(name)
    later, together, stream = [], [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(X))
        c, hits = make(X[order], **kw), []
        for x, y in zip(X[order], Y[order]):
            hits.append(c.predict(x) == y)
            c.learn(x, y)
        stream.append(np.mean(hits))
        classes = rng.permutation(int(Y.max()) + 1)
        old = set(classes[:max(1, len(classes) // 2)].tolist())
        idx = rng.permutation(len(X))
        tr, te = idx[:int(0.7 * len(X))], idx[int(0.7 * len(X)):]
        is_old = np.array([y in old for y in Y])
        A, B, teA = tr[is_old[tr]], tr[~is_old[tr]], te[is_old[te]]
        if len(teA) == 0 or len(B) == 0:
            continue
        c = make(X[A], **kw)
        c.fit(X[A], Y[A], epochs=3)
        c.fit(X[B], Y[B], epochs=3)
        later.append(c.accuracy(X[teA], Y[teA]))
        j = make(X[tr], **kw)
        j.fit(X[tr], Y[tr], epochs=3)
        together.append(j.accuracy(X[teA], Y[teA]))
    return name, cname, np.mean(later), np.mean(together), np.mean(stream)


if __name__ == "__main__":
    jobs = [(n, c, list(SEEDS)) for n in sensors.NAMES for c in CONFIGS]
    with ProcessPoolExecutor(4) as pool:
        res = {(n, c): (a, b, s) for n, c, a, b, s in pool.map(run, jobs)}
    print(f"{'option set':30}" + "".join(f"{n[:14]:>16}" for n in sensors.NAMES) + f"{'average':>10}")
    for what, k in (("later", 0), ("together", 1), ("stream", 2)):
        print(f"-- {what}")
        for c in CONFIGS:
            vals = [res[(n, c)][k] for n in sensors.NAMES]
            print(f"{c:30}" + "".join(f"{v:16.3f}" for v in vals) + f"{np.mean(vals):10.3f}")
