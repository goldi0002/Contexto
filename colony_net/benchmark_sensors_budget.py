"""Per-phase cell budget / nearest-centre decision / exemplars on the five sensor datasets.

Same protocol, splits and seed policy as benchmark_learned_continual.py: random 70/30 split,
classes permuted, first half = 'old'; 'later' = learn old classes, then ONLY the other half,
score old-class test series among all classes; 'together' = one fit on all train series, same
old-class test series. Learned features (L+raw8: k=8,K=64,grid=2,alpha=0.5,raw=8) are fitted on
the old-class train series (later) or all train series (together). Radius policy as before
(rf=0.5). Colony: vote_k=1, protect=True, 3 epochs, max_cells 3000.

A config is a string  b<frac>_p<power>_e<exemplars>_s<0|1>_r<0|1>  (any part may be omitted):
  b  cell budget per phase = max(1, round(frac * #training series of that phase)); b0 = none
     (applied to every phase, also the first; together: frac x all train series)
  p  decision_power (0 = nearest centre, 0.5 = the old default)
  e  exemplars per class
  s  spacing=0.5 (s1: from a ring of raw samples, s2: from the class's own cell centres, no raw samples)
  r  rehearsal (rehearse=2, scale=2, mix=0.7)
'ref' = b0_p0.5_e0_s1_r1 = the previous best 'later' recipe.

    OMP_NUM_THREADS=1 python3 benchmark_sensors_budget.py --seeds 700-704 --workers 3 \
        --spaces raw,L+raw8 --grid full
    OMP_NUM_THREADS=1 python3 benchmark_sensors_budget.py --seeds 1100-1109 --configs ref,<best>
"""
import argparse
import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import sensors
from benchmark_learned_sensors import Features, LENGTH, knn_acc
from colony import Colony

FEAT = dict(k=8, K=64, grid=2, alpha=0.5, raw=8, pca=0)
RF = 0.5


def parse(cfg):
    d = dict(b=0.0, p=0.5, e=0, s=0, r=0)
    if cfg == "ref":
        cfg = "b0_p0.5_e0_s1_r1"
    for part in cfg.split("_"):
        d[part[0]] = float(part[1:])
    return d


def make(F0, d, cap=3000):
    s = F0[:30]
    dm = np.sqrt(((s[:, None] - s[None]) ** 2).sum(2))
    med = float(np.median(dm[dm > 0]))
    kw = dict(protect=True, decision_power=d["p"], exemplars=int(d["e"]))
    if d["s"]:
        kw["spacing"] = 0.5
        if d["s"] == 2:                      # s2: spacing from the class's own cell centres only, no raw samples kept
            kw["spacing_source"] = "cells"
        if d["s"] == 3:                      # s3: ring of raw samples only until the class has 30 cells, then cells only
            kw["spacing_source"] = "auto"
        if d["s"] == 4:                      # s4: same with 150 cells
            kw["spacing_source"] = "auto"; kw["spacing_min_cells"] = 150
    return Colony(r0=RF * med, r_min=0.12 * RF * med, max_cells=cap, vote_k=1, **kw)


def budget(d, n):
    return max(1, int(round(d["b"] * n))) if d["b"] > 0 else None


def fit(c, F, Y, d, reh):
    kw = dict(rehearse=2.0, rehearse_scale=2.0, rehearse_mix=0.7) if reh else {}
    c.fit(F, Y, epochs=3, max_new_cells=budget(d, len(F)), **kw)


def job(args):
    name, seed, cfgs, spaces = args
    X, Y, _ = sensors.load(name, LENGTH)
    channels = X.shape[1] // LENGTH
    rng = np.random.default_rng(seed)
    classes = rng.permutation(int(Y.max()) + 1)
    old = set(classes[:max(1, len(classes) // 2)].tolist())
    idx = rng.permutation(len(X))
    tr, te = idx[:int(0.7 * len(X))], idx[int(0.7 * len(X)):]
    is_old = np.array([y in old for y in Y])
    A, B, teA = tr[is_old[tr]], tr[~is_old[tr]], te[is_old[te]]
    out = dict(name=name, seed=seed, res={})
    if len(teA) == 0 or len(B) == 0:
        return out
    out["knn"] = knn_acc(X[tr], Y[tr], X[teA], Y[teA])
    cache = {}
    for sp in spaces:
        if sp == "raw":
            fa = ft = lambda Z: Z
        else:
            fa = Features(FEAT, channels, seed).fit(X[A])
            ft = Features(FEAT, channels, seed).fit(X[tr])
        FA, FB, Fte, Ftr, FteT = fa(X[A]), fa(X[B]), fa(X[teA]), ft(X[tr]), ft(X[teA])
        for cfg in cfgs:
            d = parse(cfg)
            c = make(FA, d)
            fit(c, FA, Y[A], d, False)
            fit(c, FB, Y[B], d, d["r"])
            later, cells = c.accuracy(Fte, Y[teA]), c.n
            tk = (sp, d["b"], d["p"], d["s"])      # together ignores rehearsal / exemplars
            if tk not in cache:
                j = make(Ftr, dict(d, e=0))
                fit(j, Ftr, Y[tr], d, False)
                cache[tk] = (j.accuracy(FteT, Y[teA]), j.n)
            out["res"][(sp, cfg)] = (later, cache[tk][0], cells, cache[tk][1])
    return out


def parse_seeds(s):
    a, b = s.split("-")
    return list(range(int(a), int(b) + 1))


def full_grid():
    return [f"b{b}_p{p}_e{e}_s{s}_r{r}" for b, p, e, s, r in
            itertools.product([0, 0.1, 0.2, 0.4], [0, 0.5], [0, 2, 5], [0, 1], [0, 1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="700-704")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--spaces", default="raw,L+raw8")
    ap.add_argument("--grid", default="")
    ap.add_argument("--configs", default="ref")
    ap.add_argument("--datasets", default=",".join(sensors.NAMES))
    a = ap.parse_args()
    cfgs = full_grid() if a.grid == "full" else a.configs.split(",")
    spaces, names = a.spaces.split(","), a.datasets.split(",")
    jobs = [(n, s, cfgs, spaces) for n in names for s in parse_seeds(a.seeds)]
    t = time.time()
    res = []
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(job, jobs):
            res.append(r)
            print(f"done {r['name']} {r['seed']} [{time.time() - t:.0f}s]", file=sys.stderr, flush=True)
    print(f"seeds {a.seeds}; per dataset: later | together | cells(later)")
    print(f"{'space config':34}" + "".join(f"{n[:9]:>17}" for n in names) + f"{'average':>22}")
    kn = [np.mean([r["knn"] for r in res if r["name"] == n and "knn" in r]) for n in names]
    print(f"{'kNN raw':34}" + "".join(f"{v:17.3f}" for v in kn) + f"{np.mean(kn):22.3f}")
    for sp in spaces:
        for cfg in cfgs:
            k = (sp, cfg)
            M = np.array([np.mean([r["res"][k] for r in res if r["name"] == n and k in r["res"]], axis=0)
                          for n in names])
            print(f"{sp + ' ' + cfg:34}" + "".join(f"{m[0]:6.3f}|{m[1]:.3f}|{m[2]:4.0f}" for m in M)
                  + f"{M[:, 0].mean():9.3f}|{M[:, 1].mean():.3f}|{M[:, 2].mean():5.0f}", flush=True)


if __name__ == "__main__":
    main()
