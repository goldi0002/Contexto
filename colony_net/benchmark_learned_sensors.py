"""Learned 1-D patch features vs the plain feature pipeline, on the five sensor datasets.

For every (dataset, seed): random 70/30 split of the series (same recipe as
benchmark_continual.py). Hyper-parameters of the learned features are chosen on a
validation set carved from the TRAIN part only (30% of it); the test part is only
scored once with the chosen setting (re-fit on the full train part).

  raw colony   : sensors.py vectors (64 points per channel, standardised) into the
                 colony exactly as benchmark_sensors.py (r0 = 0.5 x median distance of
                 the first 30 arrivals, r_min = 0.06 x median, vote_k=1, 3 epochs)
  raw tuned    : same, but the radius factor is picked on validation from {0.5, 1}
  learned      : PatchDictionary1D codes (+ standardise, optional PCA) into the same colony,
                 same r0 policy with a radius factor picked on validation
  kNN raw      : 1-nearest-neighbour on the raw vectors

Part 2 ('later'): learn half of the classes, then only the other half, report accuracy
on the first half's classes (protect + power colony; the dictionary / PCA are fitted
on the first half only), against the same model trained on everything.

    OMP_NUM_THREADS=1 python3 benchmark_learned_sensors.py [--seeds 5] [--workers 3]
"""
import argparse
import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import sensors
from colony import Colony
from learned_patches_1d import PatchDictionary1D

LENGTH = 64
PP = dict(protect=True, decision_power=0.5)
GRID = dict(k=[8, 12, 16], K=[32, 64, 128], grid=[1, 2, 4], alpha=[0.0, 0.5], raw=[0, 8],
            pca=[0, 20], rf=[0.5, 1.0])


def configs(n=16):
    allc = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    rng = np.random.default_rng(123)
    return [allc[i] for i in rng.choice(len(allc), n, replace=False)]


def make(X0, rf=0.5, cap=3000, **kw):
    s = X0[:30]
    d = np.sqrt(((s[:, None] - s[None]) ** 2).sum(2))
    med = float(np.median(d[d > 0]))
    return Colony(r0=rf * med, r_min=0.12 * rf * med, max_cells=cap, vote_k=1, **kw)


class Features:
    """dictionary + standardise + optional PCA, fitted on the given training rows only."""

    def __init__(self, cfg, channels, seed=0):
        self.cfg = cfg
        self.d = PatchDictionary1D(channels=channels, length=LENGTH, k=cfg["k"], K=cfg["K"],
                                   grid=cfg["grid"], alpha=cfg["alpha"], raw=cfg["raw"], seed=seed)

    def fit(self, X):
        self.d.fit(X)
        F = self.d.encode(X)
        self.m, self.s = F.mean(0), F.std(0) + 1e-6
        F = (F - self.m) / self.s
        self.V = None
        if self.cfg["pca"] and self.cfg["pca"] < F.shape[1]:
            self.V = np.linalg.svd(F, full_matrices=False)[2][:self.cfg["pca"]].T
        return self

    def __call__(self, X):
        F = (self.d.encode(X) - self.m) / self.s
        return F @ self.V if self.V is not None else F


def colony_acc(Ftr, Ytr, Fte, Yte, rf, **kw):
    c = make(Ftr, rf, **kw)
    c.fit(Ftr, Ytr, epochs=3)
    return c.accuracy(Fte, Yte)


def knn_acc(Xtr, Ytr, Xte, Yte):
    d = (Xte ** 2).sum(1)[:, None] - 2 * Xte @ Xtr.T + (Xtr ** 2).sum(1)[None]
    return float((Ytr[d.argmin(1)] == Yte).mean())


def tune(X, Y, tr, channels, seed, cfgs):
    """Pick the best learned config and the best raw radius factor on validation drawn from tr."""
    rng = np.random.default_rng(seed + 1000)
    p = rng.permutation(tr)
    cut = int(0.7 * len(p))
    a, v = p[:cut], p[cut:]
    raw = {rf: colony_acc(X[a], Y[a], X[v], Y[v], rf) for rf in (0.5, 1.0)}
    best, best_acc = None, -1
    for cfg in cfgs:
        f = Features(cfg, channels, seed).fit(X[a])
        acc = colony_acc(f(X[a]), Y[a], f(X[v]), Y[v], cfg["rf"])
        if acc > best_acc:
            best, best_acc = cfg, acc
    return best, best_acc, max(raw, key=raw.get), max(raw.values())


def job(args):
    name, seed, cfgs = args
    X, Y, _ = sensors.load(name, LENGTH)
    channels = X.shape[1] // LENGTH
    rng = np.random.default_rng(seed)
    classes = rng.permutation(int(Y.max()) + 1)           # same recipe as benchmark_continual
    old = set(classes[:max(1, len(classes) // 2)].tolist())
    idx = rng.permutation(len(X))
    tr, te = idx[:int(0.7 * len(X))], idx[int(0.7 * len(X)):]
    cfg, vacc, rf_raw, vraw = tune(X, Y, tr, channels, seed, cfgs)
    r = dict(name=name, seed=seed, cfg=cfg, val_learned=vacc, val_raw=vraw)
    r["knn"] = knn_acc(X[tr], Y[tr], X[te], Y[te])
    r["raw"] = colony_acc(X[tr], Y[tr], X[te], Y[te], 0.5)
    r["raw_tuned"] = colony_acc(X[tr], Y[tr], X[te], Y[te], rf_raw)
    f = Features(cfg, channels, seed).fit(X[tr])
    r["learned"] = colony_acc(f(X[tr]), Y[tr], f(X[te]), Y[te], cfg["rf"])
    r["raw_pp"] = colony_acc(X[tr], Y[tr], X[te], Y[te], 0.5, **PP)
    r["learned_pp"] = colony_acc(f(X[tr]), Y[tr], f(X[te]), Y[te], cfg["rf"], **PP)
    # 'later': old classes after new ones
    is_old = np.array([y in old for y in Y])
    A, B, teA = tr[is_old[tr]], tr[~is_old[tr]], te[is_old[te]]
    if len(teA) and len(B):
        c = make(X[A], 0.5, **PP)
        c.fit(X[A], Y[A], epochs=3)
        c.fit(X[B], Y[B], epochs=3)
        r["raw_later"] = c.accuracy(X[teA], Y[teA])
        r["raw_tog_old"] = colony_acc(X[tr], Y[tr], X[teA], Y[teA], 0.5, **PP)
        fa = Features(cfg, channels, seed).fit(X[A])
        c = make(fa(X[A]), cfg["rf"], **PP)
        c.fit(fa(X[A]), Y[A], epochs=3)
        c.fit(fa(X[B]), Y[B], epochs=3)
        r["learned_later"] = c.accuracy(fa(X[teA]), Y[teA])
        r["learned_tog_old"] = colony_acc(f(X[tr]), Y[tr], f(X[teA]), Y[teA], cfg["rf"], **PP)
        r["knn_old"] = knn_acc(X[tr], Y[tr], X[teA], Y[teA])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--configs", type=int, default=16)
    a = ap.parse_args()
    cfgs = configs(a.configs)
    jobs = [(n, 600 + s, cfgs) for n in sensors.NAMES for s in range(a.seeds)]
    t = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        res = []
        for r in pool.map(job, jobs):
            res.append(r)
            print(f"{r['name']:17} seed {r['seed']} learned {r['learned']:.3f} raw {r['raw']:.3f} "
                  f"knn {r['knn']:.3f} cfg {r['cfg']}  [{time.time() - t:.0f}s]", flush=True)
    keys = [("knn", "kNN raw"), ("raw", "colony raw (as benchmark_sensors)"), ("raw_tuned", "colony raw, r0 factor tuned"),
            ("learned", "colony learned 1-D patches"), ("raw_pp", "raw, protect+power"),
            ("learned_pp", "learned, protect+power")]
    print("\nTOGETHER (batch, 70/30 split, accuracy on whole test part; mean over seeds)")
    print(f"{'method':36}" + "".join(f"{n[:12]:>14}" for n in sensors.NAMES) + f"{'average':>10}")
    for k, lab in keys:
        v = [np.mean([r[k] for r in res if r["name"] == n]) for n in sensors.NAMES]
        print(f"{lab:36}" + "".join(f"{x:14.3f}" for x in v) + f"{np.mean(v):10.3f}")
    print("\nLATER (accuracy on first-half classes; protect+power colony)")
    keys2 = [("raw_later", "raw later"), ("raw_tog_old", "raw together"), ("learned_later", "learned later"),
             ("learned_tog_old", "learned together"), ("knn_old", "kNN")]
    print(f"{'method':36}" + "".join(f"{n[:12]:>14}" for n in sensors.NAMES) + f"{'average':>10}")
    for k, lab in keys2:
        v = [np.mean([r[k] for r in res if r["name"] == n and k in r]) for n in sensors.NAMES]
        print(f"{lab:36}" + "".join(f"{x:14.3f}" for x in v) + f"{np.mean(v):10.3f}")
    print("\nchosen configs:")
    for r in res:
        print(r["name"], r["seed"], r["cfg"], f"val learned {r['val_learned']:.3f} raw {r['val_raw']:.3f}")


if __name__ == "__main__":
    main()
