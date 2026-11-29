"""Forgetting fixes applied in the feature space of learned 1-D patch features.

Protocol as benchmark_continual.py / benchmark_learned_sensors.py: random 70/30 split,
classes permuted, first half = 'old'. 'later': learn old classes, then ONLY the other half,
score old-class test series (judged among all classes). 'together': same model trained on all
train series, scored on the old-class test series. For learned features the dictionary,
standardisation and PCA are fitted on the old-class TRAIN series only (later) or on all
TRAIN series (together). Radius policy: r0 = rf x median pairwise distance of the first 30
arrivals IN FEATURE SPACE, r_min = 0.12 x r0 (so 0.06 x median when rf=0.5).
The learned-feature hyper-parameters are fixed for all datasets (no per-dataset tuning).

    OMP_NUM_THREADS=1 python3 benchmark_learned_continual.py --seeds 700-704 --workers 2
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import sensors
from benchmark_learned_sensors import Features, LENGTH, knn_acc
from colony import Colony

PP = dict(protect=True, decision_power=0.5)
GEO = dict(PP, geometric_shrink=0.5)
# name -> (Colony options, rehearse, rehearse_scale, rehearse_mix)
OPTS = {
    "pp": (PP, 0.0, 1.0, 0.0),
    "pp+geo": (GEO, 0.0, 1.0, 0.0),
    "pp+reh": (PP, 2.0, 2.0, 0.0),
    "pp+geo+reh": (GEO, 2.0, 2.0, 0.0),
    "pp+spS": (dict(PP, spacing=0.5), 0.0, 1.0, 0.0),
    "pp+spC": (dict(PP, spacing=0.5, spacing_source="cells"), 0.0, 1.0, 0.0),
    "pp+reh+spS": (dict(PP, spacing=0.5), 2.0, 2.0, 0.0),
    "pp+geo+reh+spS": (dict(GEO, spacing=0.5), 2.0, 2.0, 0.0),
    "pp+geo+reh+spC": (dict(GEO, spacing=0.5, spacing_source="cells"), 2.0, 2.0, 0.0),
    "pp+geo+reh+spS+mix": (dict(GEO, spacing=0.5), 2.0, 2.0, 0.7),
    "pp+geo+reh+spC+mix": (dict(GEO, spacing=0.5, spacing_source="cells"), 2.0, 2.0, 0.7),
    "pp+reh+spS+mix": (dict(PP, spacing=0.5), 2.0, 2.0, 0.7),
}
FEATS = {  # fixed learned-feature configs (k=8, K=64, grid=2, alpha=0.5)
    "L": dict(k=8, K=64, grid=2, alpha=0.5, raw=0, pca=0),
    "L+raw8": dict(k=8, K=64, grid=2, alpha=0.5, raw=8, pca=0),
    "L+pca20": dict(k=8, K=64, grid=2, alpha=0.5, raw=0, pca=20),
}


def make(F0, rf, cap=3000, **kw):
    s = F0[:30]
    d = np.sqrt(((s[:, None] - s[None]) ** 2).sum(2))
    med = float(np.median(d[d > 0]))
    return Colony(r0=rf * med, r_min=0.12 * rf * med, max_cells=cap, vote_k=1, **kw)


def later_acc(FA, YA, FB, YB, Fte, Yte, rf, opt):
    kw, reh, sc, mix = OPTS[opt]
    c = make(FA, rf, **kw)
    c.fit(FA, YA, epochs=3)
    c.fit(FB, YB, epochs=3, rehearse=reh, rehearse_scale=sc, rehearse_mix=mix)
    return c.accuracy(Fte, Yte)


def job(args):
    name, seed, feats, opts, rfs, with_raw = args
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
    spaces = {}
    if with_raw:
        spaces["raw"] = (lambda Z: Z, lambda Z: Z)
    for f in feats:
        spaces[f] = (Features(FEATS[f], channels, seed).fit(X[A]),
                     Features(FEATS[f], channels, seed).fit(X[tr]))
    for sp, (fa, ft) in spaces.items():
        FA, FB, Fte, Ftr = fa(X[A]), fa(X[B]), fa(X[teA]), ft(X[tr])
        FteT = ft(X[teA])
        for opt in opts:
            for rf in rfs:
                later = later_acc(FA, Y[A], FB, Y[B], Fte, Y[teA], rf, opt)
                j = make(Ftr, rf, **OPTS[opt][0])
                j.fit(Ftr, Y[tr], epochs=3)
                out["res"][(sp, opt, rf)] = (later, j.accuracy(FteT, Y[teA]))
    return out


def parse_seeds(s):
    a, b = s.split("-")
    return list(range(int(a), int(b) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="700-704")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--feats", default="L")
    ap.add_argument("--opts", default=",".join(OPTS))
    ap.add_argument("--rfs", default="0.5")
    ap.add_argument("--raw", type=int, default=1)
    ap.add_argument("--datasets", default=",".join(sensors.NAMES))
    a = ap.parse_args()
    feats, opts = a.feats.split(","), a.opts.split(",")
    rfs = [float(v) for v in a.rfs.split(",")]
    names = a.datasets.split(",")
    jobs = [(n, s, feats, opts, rfs, bool(a.raw)) for n in names for s in parse_seeds(a.seeds)]
    t = time.time()
    res = []
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(job, jobs):
            res.append(r)
            print(f"done {r['name']} {r['seed']} [{time.time() - t:.0f}s]", file=sys.stderr, flush=True)
    keys = sorted({k for r in res for k in r["res"]}, key=lambda k: (k[0] != "raw", k))
    print(f"seeds {a.seeds}; accuracy on old-class test series (later | together)")
    print(f"{'space / options / rf':34}" + "".join(f"{n[:11]:>14}" for n in names) + f"{'average':>16}")
    kn = [np.mean([r["knn"] for r in res if r["name"] == n and "knn" in r]) for n in names]
    print(f"{'kNN raw (both)':34}" + "".join(f"{v:14.3f}" for v in kn) + f"{np.mean(kn):16.3f}")
    for k in keys:
        L = [np.mean([r["res"][k][0] for r in res if r["name"] == n and k in r["res"]]) for n in names]
        T = [np.mean([r["res"][k][1] for r in res if r["name"] == n and k in r["res"]]) for n in names]
        print(f"{k[0] + ' ' + k[1] + ' ' + str(k[2]):34}" + "".join(f"{l:7.3f}|{t_:.3f}" for l, t_ in zip(L, T))
              + f"{np.mean(L):9.3f}|{np.mean(T):.3f}")


if __name__ == "__main__":
    main()
