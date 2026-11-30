"""Quota placement vs same-memory kNN on class-incremental MNIST with learned patch features
(5 tasks of 2 digits, 2,500 train images per task, single head, official test set).
Rules tuned on validation images with seeds 100-101; test seeds 20-24. Same baselines/rules as benchmark_quota.py.

    OMP_NUM_THREADS=1 python3 benchmark_quota_mnist.py 400 1.0      # M, gate
"""
import sys
import numpy as np
import benchmark_incremental_learned as L
import benchmark_quota as Q
from colony import Colony


def run(seed, M, gate, final):
    feat, extra, pca = L.VARIANTS["L0 task-1 fit, PCA50"]
    tasks, val, test, _ = L.prepare(seed, feat, extra, 100, pca)
    col = Colony(max_cells=M, quota=True, quota_gate=gate, r_min=1e-3, seed=seed)
    for X, Y in tasks:
        col.fit(X, list(Y), epochs=1)
    A = np.vstack([t[0] for t in tasks]); ya = np.concatenate([t[1] for t in tasks])
    Xe, ye = test if final else (np.vstack([v[0] for v in val]), np.concatenate([v[1] for v in val]))
    n = col.n; Cc, Yc = col.C[:n].copy(), col.Y[:n].copy()
    rr = np.random.default_rng(seed + 50)
    sub = rr.choice(len(A), min(n, len(A)), replace=False)
    sets = {"colony quota": (Cc, Yc), "kNN random": (A[sub], ya[sub]), "kNN all (ceiling)": (A, ya)}
    for name, fn in (("kNN k-means offline", Q.kmeans), ("kNN k-means online", Q.online_kmeans)):
        P, PY = [], []
        for c in np.unique(Yc):
            G = fn(A[ya == c], int((Yc == c).sum()), rr); P.append(G); PY += [c] * len(G)
        sets[name] = (np.vstack(P), np.array(PY))
    return {k: {r: float(np.mean(Q.predict(C, Y, Xe, r, ncls=10) == ye)) for r in Q.RULES} for k, (C, Y) in sets.items()}, n


if __name__ == "__main__":
    M, gate = int(sys.argv[1]), float(sys.argv[2])
    def collect(seeds, final):
        acc = {}
        for s in seeds:
            res, n = run(s, M, gate, final)
            for k, d in res.items():
                for r, v in d.items():
                    acc.setdefault(k, {}).setdefault(r, []).append(v)
        return acc
    val = collect((100, 101), False)
    choice = {k: max(d, key=lambda r: np.mean(d[r])) for k, d in val.items()}
    test = collect(range(20, 25), True)
    print(f"TEST MNIST M={M} gate={gate} (5 seeds, mean +- std; rule picked on validation)")
    for k, r in choice.items():
        v = np.array(test[k][r]); print(f"  {k:22} {str(r):22} {v.mean():.4f} +- {v.std():.4f}", flush=True)
