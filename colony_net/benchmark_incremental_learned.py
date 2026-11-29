"""Class-incremental MNIST with LEARNED patch features and the forgetting options combined.

Same protocol as benchmark_incremental_mnist.py (tasks {0,1}..{8,9}, N_TASK=2500 train images per
task, single head over all seen classes, official test set, 3 seeds, same MLP/kNN baselines), but the
colony runs on learned patch features instead of blur+cosine+PCA30:
  PatchDictionary (growth + k-means, k=6, K=100) or ColonyPatches, alpha=1.0, max-pool 3x3,
  cosine, PCA50, cosine.
The dictionary and the PCA are fitted on task-1 training images ONLY (optionally plus a small
number of stored extra images, see --extra) and then frozen: honest incremental protocol.
r0 / r_min and the rehearsal amount are chosen on a validation set made of held-out TRAIN images of
the seen tasks (N_VAL per task, disjoint from the task subsets); the test set is only scored for the
final configurations.

    python3 benchmark_incremental_learned.py --stage explore --seed 0 ...
    python3 benchmark_incremental_learned.py --stage final
"""
import argparse
import itertools
import os
import time

import numpy as np

import metrics as M
import mnist
from colony import Colony
from learned_patches import PatchDictionary
from colony_patches import ColonyPatches
import benchmark_incremental_mnist as B

TASKS, N_TASK, N_VAL, EPOCHS = B.TASKS, B.N_TASK, B.N_VAL, B.EPOCHS
CACHE = os.environ.get("FEAT_CACHE", "/tmp/claude-0/-home-user-Contexto/36e89820-296a-52cb-b457-4ffd339f5eb2/scratchpad/cache")


def prepare(seed, feat="pd", extra=0, K=100, pca=50):
    """Features for per-task train subsets, per-task validation sets and the test set.
    Dictionary + PCA fitted on task 1's training images (+ `extra` stored images of EACH later
    task, taken from its training subset), then frozen."""
    os.makedirs(CACHE, exist_ok=True)
    fn = f"{CACHE}/{feat}_s{seed}_e{extra}_K{K}_p{pca}.npz"
    if not os.path.exists(fn):
        Xall, Yall, Xte, Yte = mnist.load()
        rng = np.random.default_rng(seed)
        tr, va = [], []
        for t in TASKS:
            pool = rng.permutation(np.nonzero(np.isin(Yall, t))[0])
            tr.append(pool[:N_TASK]); va.append(pool[N_TASK:N_TASK + N_VAL])
        fit_idx = tr[0]
        if extra:
            fit_idx = np.concatenate([fit_idx] + [tr[k][:extra] for k in range(1, 5)])
        if feat == "pd":
            d = PatchDictionary(k=6, K=K, grid=3, mode="growth", pool="max", alpha=1.0, seed=seed).fit(Xall[fit_idx])
        else:
            d = ColonyPatches(k=6, K=K, grid=3, pool="max", alpha=1.0, seed=seed).fit(Xall[fit_idx])
        L = d.encode(Xall[fit_idx])
        p = M.PCA(pca, 0.0).fit(M.cosine(L))
        f = lambda X: M.cosine(p(M.cosine(d.encode(X))))
        out = dict(ex=f(Xte), ey=Yte, ncell=len(d.D))
        for i in range(5):
            out[f"tx{i}"], out[f"ty{i}"] = f(Xall[tr[i]]), Yall[tr[i]]
            out[f"vx{i}"], out[f"vy{i}"] = f(Xall[va[i]]), Yall[va[i]]
        np.savez(fn, **out)
    z = np.load(fn)
    return ([(z[f"tx{i}"], z[f"ty{i}"]) for i in range(5)], [(z[f"vx{i}"], z[f"vy{i}"]) for i in range(5)],
            (z["ex"], z["ey"]), int(z["ncell"]))


def run_colony(tasks, val, test, seed, kw, fitkw, r0, rmin, use_test=False, max_cells=15000, epochs=None):
    c = Colony(r0=r0, r_min=rmin, max_cells=max_cells, vote_k=1, route=True, seed=seed, **kw)
    res = {"val": [], "test": [], "first": [], "cells": [], "raw": []}
    for k, (X, Y) in enumerate(tasks):
        c.fit(X, Y, epochs=epochs or EPOCHS, **(fitkw if k else {}))
        pf = lambda Z, seen: c.predict_many(Z)
        Xv = np.vstack([v[0] for v in val[:k + 1]]); Yv = np.concatenate([v[1] for v in val[:k + 1]])
        res["val"].append(B.score(pf, Xv, Yv, k)[0])
        res["cells"].append(c.n)
        res["raw"].append(sum(len(v) for v in c._seen.values()))
        if use_test:
            a, f1 = B.score(pf, test[0], test[1], k)
            res["test"].append(a); res["first"].append(f1)
    return res


REH = dict(rehearse=1.0, rehearse_scale=2.0, rehearse_mix=0.7)
CONFIGS = {   # name -> (Colony options, fit options for tasks 2..5)
    "none":      (dict(), {}),
    "pp":        (dict(protect=True, decision_power=0.5), {}),
    "pp+sp":     (dict(protect=True, decision_power=0.5, spacing=0.5), {}),
    "pp+sp+reh": (dict(protect=True, decision_power=0.5, spacing=0.5), REH),
    "pp+reh":    (dict(protect=True, decision_power=0.5), REH),
    "pp+geo":    (dict(protect=True, decision_power=0.5, geometric_shrink=0.5), {}),
    "pp+geo+reh": (dict(protect=True, decision_power=0.5, geometric_shrink=0.5), REH),
}


def explore(a):
    t0 = time.time()
    tasks, val, test, nc = prepare(a.seed, a.feat, a.extra, a.K, a.pca)
    print(f"features {a.feat} extra={a.extra} K={a.K} pca={a.pca} ready {time.time()-t0:.0f}s", flush=True)
    for cfg in a.cfg.split(","):
        kw, fk = CONFIGS[cfg]
        kw = {**kw, **eval(f'dict({a.kw})')}
        for rehm, r0, rm in itertools.product([float(v) for v in a.reh.split(",")], [float(v) for v in a.r0.split(",")],
                                              [float(v) for v in a.rmin.split(",")]):
            fk2 = dict(fk)
            if fk2:
                fk2["rehearse"] = rehm
            t = time.time()
            r = run_colony(tasks, val, test, a.seed, kw, fk2, r0, rm, max_cells=a.maxcells, epochs=a.epochs)
            print(f"{a.feat} e{a.extra} {cfg:10} reh={rehm if fk2 else '-'} r0={r0} rmin={rm}: val avg {np.mean(r['val']):.3f} "
                  f"final {r['val'][-1]:.3f} per-task {' '.join(f'{v:.3f}' for v in r['val'])} cells {r['cells']} "
                  f"raw {r['raw'][-1]} {time.time()-t:.0f}s", flush=True)



# ---------------- final stage: select r0/r_min on validation (seed 0), then 3 seeds on the test set ----------
VARIANTS = {   # name -> (feature kind, extra images per later task for dictionary/PCA fit, PCA dim)
    "L0 task-1 fit, PCA50": ("pd", 0, 50),
    "L1 task-1 + 100/task fit, PCA50": ("pd", 100, 50),
    "L2 task-1 fit, PCA30": ("pd", 0, 30),
}
GRID = [(r0, rm) for r0 in (0.3, 0.45, 0.6, 0.8) for rm in (0.05, 0.15)]
FINAL_EPOCHS = 1
ABL = ["none", "pp", "pp+sp", "pp+sp+reh"]


def select(variant):
    feat, extra, pca = VARIANTS[variant]
    tasks, val, test, _ = prepare(0, feat, extra, 100, pca)
    kw, fk = CONFIGS["pp+sp"]
    sc = {g: np.mean(run_colony(tasks, val, test, 0, kw, fk, g[0], g[1], max_cells=40000, epochs=FINAL_EPOCHS)["val"]) for g in GRID}
    return max(sc, key=sc.get), sc


def knn_learned(tasks, val, test):
    res = {"test": [], "first": []}
    sx, sy = [], []
    for k, (X, Y) in enumerate(tasks):
        sx.append(X); sy.append(Y)
        A, Bb = np.vstack(sx), np.concatenate(sy)
        a, f1 = B.score(lambda Z, seen: B.knn_predict(A, Bb, Z), test[0], test[1], k)
        res["test"].append(a); res["first"].append(f1)
    return res


def final_job(args):
    kind, name, seed, variant, cfg, r0, rm = args
    t0 = time.time()
    if kind == "base":                       # baselines on the ORIGINAL blur+cosine+PCA30 features (as in benchmark_incremental_mnist.py)
        tasks, val, test = B.prepare(seed)
        r = B.run_method(name, tasks, val, test, seed)
        r["cells"], r["raw"] = [0] * 5, [0] * 5
    elif kind == "knn_learned":
        feat, extra, pca = VARIANTS[variant]
        tasks, val, test, _ = prepare(seed, feat, extra, 100, pca)
        r = knn_learned(tasks, val, test); r["cells"], r["raw"] = [0] * 5, [0] * 5
    else:
        feat, extra, pca = VARIANTS[variant]
        tasks, val, test, _ = prepare(seed, feat, extra, 100, pca)
        kw, fk = CONFIGS[cfg]
        r = run_colony(tasks, val, test, seed, kw, fk, r0, rm, use_test=True, max_cells=40000, epochs=FINAL_EPOCHS)
    r["time"] = time.time() - t0
    return args, r


def final(a):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(a.workers) as pool:
        for v in VARIANTS:                   # build + cache features first (parallel over seeds)
            list(pool.map(_prep, [(v, s) for s in range(a.seeds)]))
        sel = dict(zip(VARIANTS, pool.map(select, VARIANTS)))
        jobs = []
        for v in VARIANTS:
            r0, rm = sel[v][0]
            print(f"{v}: validation avg by (r0, r_min) on seed 0: " + ", ".join(f"{g}:{x:.3f}" for g, x in sel[v][1].items()),
                  f"-> r0={r0} r_min={rm}", flush=True)
            for cfg in (ABL if v.startswith("L0") else ["pp+sp"]):
                for s in range(a.seeds):
                    jobs.append(("col", cfg, s, v, cfg, r0, rm))
        jobs += [("knn_learned", "kNN on learned feats", s, "L0 task-1 fit, PCA50", None, 0, 0) for s in range(a.seeds)]
        jobs += [("base", n, s, None, None, 0, 0) for n in ("MLP fine-tune", "MLP + replay 200", "kNN (all seen)") for s in range(a.seeds)]
        out = list(pool.map(final_job, jobs))
    print(f"\nTEST accuracy on all seen classes after task 1..5; first-task classes at the end; average over tasks "
          f"(mean+-std, {a.seeds} seeds); colony epochs={FINAL_EPOCHS}")
    print(f"{'method':46}" + "".join(f"{'T' + str(i + 1):>13}" for i in range(5)) + f"{'first@end':>13}{'average':>13}{'cells':>8}{'raw':>6}")
    cell = lambda x: f"{x.mean():.3f}+-{x.std():.3f}"
    keys = []
    for args, r in out:
        k = (args[0], args[1], args[3])
        if k not in keys:
            keys.append(k)
    for k in keys:
        rs = [r for args, r in out if (args[0], args[1], args[3]) == k]
        T = np.array([r["test"] for r in rs]); F = np.array([r["first"][-1] for r in rs])
        label = {"col": f"colony {k[1]} [{(k[2] or "")[:2]}]", "knn_learned": "kNN on learned feats [L0]", "base": k[1] + " [blur PCA30]"}[k[0]]
        print(f"{label:46}" + "".join(f"{cell(T[:, i]):>13}" for i in range(5)) + f"{cell(F):>13}{cell(T.mean(1)):>13}"
              f"{int(np.mean([r['cells'][-1] for r in rs])):8d}{int(np.mean([r['raw'][-1] for r in rs])):6d}", flush=True)


def _prep(args):
    v, s = args
    feat, extra, pca = VARIANTS[v]
    prepare(s, feat, extra, 100, pca)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="explore")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--feat", default="pd")
    ap.add_argument("--extra", type=int, default=0)
    ap.add_argument("--K", type=int, default=100)
    ap.add_argument("--pca", type=int, default=50)
    ap.add_argument("--cfg", default="pp,pp+sp")
    ap.add_argument("--r0", default="0.3,0.45")
    ap.add_argument("--rmin", default="0.05")
    ap.add_argument("--maxcells", type=int, default=15000)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--kw", default="")
    ap.add_argument("--reh", default="1.0")
    a = ap.parse_args()
    ap2 = None
    if a.stage == "explore":
        explore(a)
    else:
        final(a)
