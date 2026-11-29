"""Class-incremental MNIST, colony-side fixes: per-task cell budget, nearest-center decision,
optional exemplar buffer of REAL samples. Features/baselines are those of
benchmark_incremental_mnist.py (unchanged). Colony options are in colony.py (opt-in).

    python3 benchmark_incremental_fix.py --explore   # validation-only sweep (seed 0, nothing tuned on test)
    python3 benchmark_incremental_fix.py             # final table: 3 seeds, test scored once per config
"""
import argparse, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import benchmark_incremental_mnist as B
from colony import Colony

R0, R_MIN, EPOCHS = B.R0, B.R_MIN, B.EPOCHS
# decision_power=0: nearest cell center wins (radius ignored at decision time);
# protect: cells that ever fired on their class cannot die; budget: max new cells per task.
FIX = dict(protect=True, decision_power=0.0)
FINAL = {
    "fix: budget350, 0 exemplars":   (dict(FIX), 350),
    "fix: budget350, 200 exemplars": (dict(FIX, exemplars=20), 350),
    "fix: budget500, 200 exemplars": (dict(FIX, exemplars=20), 500),
}
EXPLORE = {}
for b in (100, 200, 350, 500, 1000, 2000):
    for e in (0, 5, 20, 40):
        EXPLORE[f"budget{b} ex/class{e}"] = (dict(FIX, exemplars=e), b)
EXPLORE["budget350 ex20 power0.5"] = (dict(FIX, exemplars=20, decision_power=0.5), 350)
EXPLORE["budget350 ex20 geometric"] = (dict(FIX, exemplars=20, geometric_shrink=0.5), 350)
EXPLORE["unbudgeted ex20"] = (dict(FIX, exemplars=20), None)
EXPLORE["unbudgeted ex0 (cap 15000)"] = (dict(FIX), None)


def run_fix(cfg, budget, tasks, val, test, seed):
    model = Colony(r0=R0, r_min=R_MIN, max_cells=15000, vote_k=1, route=True, seed=seed, **cfg)
    res = {"val": [], "test": [], "first": [], "cells": []}
    pf = lambda Z, seen: model.predict_many(Z)
    for k, (X, Y) in enumerate(tasks):
        model.fit(X, Y, epochs=EPOCHS, max_new_cells=budget)
        Xv = np.vstack([v[0] for v in val[:k + 1]]); Yv = np.concatenate([v[1] for v in val[:k + 1]])
        res["val"].append(B.score(pf, Xv, Yv, k)[0])
        if test is not None:
            a, f1 = B.score(pf, test[0], test[1], k)
            res["test"].append(a); res["first"].append(f1)
        res["cells"].append(model.n)
    res["ex"] = sum(len(v) for v in model._mem.values())
    return res


def job(a):
    name, seed, final = a
    t0 = time.time()
    tasks, val, test = B.prepare(seed)
    if name in FINAL or name in EXPLORE:
        cfg, b = (FINAL if final else EXPLORE)[name]
        r = run_fix(cfg, b, tasks, val, test if final else None, seed)
    else:
        r = B.run_method(name, tasks, val, test, seed)
    r["time"] = time.time() - t0
    return name, seed, r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--explore", action="store_true")
    ap.add_argument("--seeds", type=int, default=3); a = ap.parse_args()
    if a.explore:
        with ProcessPoolExecutor(2) as pool:
            for name, seed, r in pool.map(job, [(n, 0, False) for n in EXPLORE]):
                v = r["val"]
                print(f"{name:28} val " + " ".join(f"{x:.3f}" for x in v) + f"  avg {np.mean(v):.3f}  cells {r['cells'][-1]} ex {r['ex']}", flush=True)
    else:
        methods = list(FINAL) + ["MLP fine-tune", "MLP + replay 200", "kNN (all seen)"]
        with ProcessPoolExecutor(2) as pool:
            out = list(pool.map(job, [(n, s, True) for n in methods for s in range(a.seeds)]))
        print(f"TEST accuracy on all seen classes after task 1..5, first-task classes at end, average, memory (mean of {a.seeds} seeds)")
        print(f"{'method':32}" + "".join(f"{'T' + str(i + 1):>14}" for i in range(5)) + f"{'first@end':>14}{'average':>14}  memory")
        cell = lambda x: f"{x.mean():.3f}+-{x.std():.3f}"
        for n in methods:
            rs = [r for nn, s, r in out if nn == n]
            T = np.array([r["test"] for r in rs]); F = np.array([r["first"][-1] for r in rs])
            mem = (f"{np.mean([r['cells'][-1] for r in rs]):.0f} cells + {rs[0]['ex']} images" if n in FINAL else
                   "200 images + MLP weights" if "replay" in n else "MLP weights" if "MLP" in n else "12500 images")
            print(f"{n:32}" + "".join(f"{cell(T[:, i]):>14}" for i in range(5)) + f"{cell(F):>14}{cell(T.mean(1)):>14}  {mem}", flush=True)
