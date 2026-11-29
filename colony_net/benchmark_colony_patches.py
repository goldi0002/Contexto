"""Colony-native (online, unsupervised, no k-means) patch dictionary vs growth+k-means.

Protocol as benchmark_learned_patches.py: 10,000 train images (rng(0) permutation), validation
idx[50000:52000], official test scored once per final config.

    python3 benchmark_colony_patches.py --stage probe  --cfgs "name:key=val,key=val;name2:..."
    python3 benchmark_colony_patches.py --stage colony --cfgs "..."   # PCA50 + Colony(vote_k=1), r0/r_min grid on val
Config key 'kmeans=1' (with K, novelty) means the old PatchDictionary(mode='growth').
"""
import argparse
import itertools
import time

import numpy as np

import metrics as M
import mnist
from baselines import knn_accuracy
from colony import Colony
from colony_patches import ColonyPatches
from learned_patches import PatchDictionary

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="probe")
ap.add_argument("--cfgs", default="ref:kmeans=1,K=100")
ap.add_argument("--train", type=int, default=10000)
ap.add_argument("--pca", type=int, default=50)
ap.add_argument("--r0", default="0.4,0.5,0.6")
ap.add_argument("--rmin", default="0.05")
args = ap.parse_args()

Xall, Yall, Xte, Yte = mnist.load()
idx = np.random.default_rng(0).permutation(60000)
tr, va = idx[:args.train], idx[50000:52000]
Y, Yv = Yall[tr], Yall[va]


def parse(s):
    out = []
    for item in s.split(";"):
        name, _, kv = item.partition(":")
        d = {}
        for p in kv.split(","):
            if p:
                a, b = p.split("=")
                if b in ("True", "False"):
                    d[a] = b == "True"
                else:
                    try:
                        d[a] = int(b)
                    except ValueError:
                        try:
                            d[a] = float(b)
                        except ValueError:
                            d[a] = b
        out.append((name, d))
    return out


def build(d):
    d = dict(d)
    if d.pop("kmeans", 0):
        d.setdefault("alpha", 1.0); d.setdefault("pool", "max"); d.setdefault("mode", "growth")
        return PatchDictionary(**d)
    d.setdefault("alpha", 1.0)
    return ColonyPatches(**d)


def colony_fit(A, r0, rmin):
    return Colony(r0=r0, r_min=rmin, max_cells=5000, vote_k=1).fit(A, Y, epochs=3)


for name, cfg in parse(args.cfgs):
    t = time.time()
    dic = build(cfg).fit(Xall[tr])
    tfit = time.time() - t
    n_det = getattr(dic, "n_alive", len(dic.D))
    L, LV = dic.encode(Xall[tr]), dic.encode(Xall[va])
    f = M.cosine
    knn = knn_accuracy(f(L), Y, f(LV), Yv)
    extra = f"born {getattr(dic,'n_born','-')} split {getattr(dic,'n_split','-')} dead {getattr(dic,'n_dead','-')} asleep {getattr(dic,'n_asleep','-')}"
    if args.stage == "probe":
        print(f"{name:14} {cfg}: detectors {n_det} knn val {knn:.4f} learn {tfit:.1f}s | {extra}", flush=True)
        continue
    pf = M.compose(M.cosine, M.PCA(args.pca).fit(M.cosine(L)), M.cosine)
    A, V = pf(L), pf(LV)
    best = (-1, None)
    for r0, rm in itertools.product([float(v) for v in args.r0.split(",")], [float(v) for v in args.rmin.split(",")]):
        c = colony_fit(A, r0, rm)
        a = c.accuracy(V, Yv)
        print(f"  {name} r0={r0} rmin={rm}: val {a:.4f} cells {c.n}", flush=True)
        if a > best[0]:
            best = (a, (r0, rm))
    r0, rm = best[1]
    te = colony_fit(A, r0, rm).accuracy(pf(dic.encode(Xte)), Yte)
    print(f"RESULT {name:14} detectors {n_det} knn {knn:.4f} val {best[0]:.4f} TEST {te:.4f} r0/rmin {r0}/{rm} learn {tfit:.1f}s | {extra}", flush=True)
