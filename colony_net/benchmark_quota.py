"""Quota placement (online k-means inside the colony) vs kNN at the SAME number of stored vectors.

Banking77 + MiniLM, class-incremental (7 tasks of 11 intents, one pass over each task, single head).
Colony: Colony(quota=True, max_cells=M), fit(epochs=1): per-class quota, sample absorbed by nearest same-class cell
(centre moves 1/count) or closest pair merged and sample becomes a cell. Baselines store exactly as many vectors, per class
the same number as the colony: kNN random subset, kNN on offline per-class k-means centres, kNN on online per-class
k-means centres (stream, same per-class count), kNN all data (ceiling). Every method's decision rule (k, metric or soft
temperature) is picked on a validation split of the training set (tuning seeds 100-102); test numbers are on seeds 0-4.

    python3 benchmark_quota.py tune [M list] [gate list]    # validation only
    python3 benchmark_quota.py final [M list] [gate list]   # test
"""
import os
import sys
from collections import defaultdict
import numpy as np
import benchmark_embeddings as B
from colony import Colony

RULES = [("knn", k, m) for k in (1, 3, 5, 9) for m in ("euc", "cos")] + [("soft", T, m) for T in (0.01, 0.03, 0.1, 0.3) for m in ("euc", "cos")]


def predict(C, Y, Q, rule, ncls=77):
    kind, p, metric = rule
    if metric == "cos":
        C = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9)
    c2 = (C * C).sum(1)
    out = []
    for i in range(0, len(Q), 400):
        q = Q[i:i + 400]
        qq = (q * q).sum(1)[:, None]
        D = np.maximum(qq - 2 * q @ C.T + c2[None], 0)
        if metric == "cos":
            D = D / np.maximum(qq, 1e-9)       # queries are unit length, so this is 2 - 2 cos
        S = np.zeros((len(q), ncls))
        if kind == "knn":
            top = np.argpartition(D, min(p, D.shape[1]) - 1, axis=1)[:, :p]
            Dt = np.take_along_axis(D, top, 1)
            for j in range(top.shape[1]):
                np.add.at(S, (np.arange(len(q)), Y[top[:, j]]), 1.0 - 1e-3 * Dt[:, j])   # ties broken by closeness
        else:
            Wt = np.exp(-(D - D.min(1, keepdims=True)) / p)
            for c in np.unique(Y):
                S[:, c] = Wt[:, Y == c].sum(1)
        out.append(S.argmax(1))
    return np.concatenate(out)


def kmeans(A, k, rng, iters=15):
    if k >= len(A):
        return A.copy()
    best = None
    for _ in range(3):                                   # k-means++ init, 3 restarts, keep the lowest inertia
        G = A[[rng.integers(len(A))]]
        d = ((A - G[0]) ** 2).sum(1)
        for _j in range(k - 1):
            i = rng.choice(len(A), p=d / d.sum()) if d.sum() > 0 else rng.integers(len(A))
            G = np.vstack([G, A[i]]); d = np.minimum(d, ((A - A[i]) ** 2).sum(1))
        for _ in range(iters):
            lab = ((A * A).sum(1)[:, None] - 2 * A @ G.T + (G * G).sum(1)[None]).argmin(1)
            for j in range(k):
                if (lab == j).any():
                    G[j] = A[lab == j].mean(0)
        inertia = ((A - G[lab]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, G)
    return best[1]


def online_kmeans(A, k, rng):
    A = A[rng.permutation(len(A))]
    if k >= len(A):
        return A.copy()
    G, n = A[:k].copy(), np.ones(k)
    for x in A[k:]:
        j = ((G - x) ** 2).sum(1).argmin(); n[j] += 1; G[j] += (x - G[j]) / n[j]
    return G


def coreset(A, k, rng):
    """k-center greedy (farthest-point) coreset: k real samples that cover the class."""
    if k >= len(A):
        return A.copy()
    best = None
    for _ in range(3):                                   # 3 random starts, keep the tightest cover
        i = int(rng.integers(len(A)))
        sel = [i]
        d = np.maximum(((A - A[i]) ** 2).sum(1), 0)
        for _j in range(k - 1):
            i = int(d.argmax())
            sel.append(i)
            d = np.minimum(d, np.maximum(((A - A[i]) ** 2).sum(1), 0))
        if best is None or d.max() < best[0]:
            best = (float(d.max()), A[sel].copy())
    return best[1]


def stream(seed, Xtr, ytr, M, gate):
    r = np.random.default_rng(seed)
    classes = r.permutation(77)
    tasks = [classes[i:i + 11] for i in range(0, 77, 11)]
    fit_idx, val_idx = B.split(Xtr, ytr, seed)
    col = Colony(max_cells=M, quota=True, quota_gate=gate, r_min=1e-3, seed=seed)
    allx, ally = [], []
    for t in tasks:
        m = fit_idx[np.isin(ytr[fit_idx], t)]
        col.fit(Xtr[m], list(ytr[m]), epochs=1)
        allx.append(Xtr[m]); ally.append(ytr[m])
    return col, np.vstack(allx), np.concatenate(ally), val_idx


def evaluate(seed, Xtr, ytr, Xte, yte, M, gate, final):
    col, A, ya, val_idx = stream(seed, Xtr, ytr, M, gate)
    Xe, ye = (Xte, yte) if final else (Xtr[val_idx], ytr[val_idx])
    n = col.n; Cc, Yc = col.C[:n].copy(), col.Y[:n].copy()
    rr = np.random.default_rng(seed + 50)
    sub = rr.choice(len(A), min(n, len(A)), replace=False)
    sets = {"colony quota": (Cc, Yc), "kNN random": (A[sub], ya[sub]), "kNN all (ceiling)": (A, ya)}
    for name, fn in (("kNN k-means offline", kmeans), ("kNN k-means online", online_kmeans), ("kNN coreset", coreset)):
        P, PY = [], []
        for c in np.unique(Yc):
            G = fn(A[ya == c], int((Yc == c).sum()), rr); P.append(G); PY += [c] * len(G)
        sets[name] = (np.vstack(P), np.array(PY))
    return {k: {rule: float(np.mean(predict(C, Y, Xe, rule) == ye))
                for rule in RULES}
            for k, (C, Y) in sets.items()}, n


def table(seeds, Xtr, ytr, Xte, yte, M, gate, final):
    acc = defaultdict(lambda: defaultdict(list)); ns = []
    for s in seeds:
        res, n = evaluate(s, Xtr, ytr, Xte, yte, M, gate, final); ns.append(n)
        for k, d in res.items():
            for rule, v in d.items():
                acc[k][rule].append(v)
    return acc, int(np.mean(ns))


if __name__ == "__main__":
    # tune: rule per method (and gate for the colony) on validation seeds 100-102; final: test seeds 0-4 with those choices
    Xtr, ytr, Xte, yte = B.load(os.environ.get("ENC", "minilm"))
    Ms = [int(m) for m in sys.argv[1].split(",")]
    gates = [float(g) for g in sys.argv[2].split(",")]
    do_final = len(sys.argv) > 3 and sys.argv[3] == "final"
    for M in Ms:
        val = {g: table(range(100, 103), Xtr, ytr, Xte, yte, M, g, False) for g in gates}
        choice = {}
        for g, (acc, n) in val.items():
            for k, d in acc.items():
                r = max(d, key=lambda q: np.mean(d[q]))
                print(f"VAL M={M} gate={g} cells={n} {k:22} {r} {np.mean(d[r]):.4f}", flush=True)
                if k not in choice or np.mean(d[r]) > choice[k][2]:
                    choice[k] = (g, r, np.mean(d[r]))
        if do_final:
            g = choice["colony quota"][0]
            acc, n = table(range(int(os.environ.get("SEED0", 0)), int(os.environ.get("SEED0", 0)) + 5), Xtr, ytr, Xte, yte, M, g, True)
            print(f"TEST M={M} colony gate={g} cells={n} (5 seeds, mean +- std)")
            for k, d in acc.items():
                r = choice[k][1]
                print(f"  {k:22} rule {r}  {np.mean(d[r]):.4f} +- {np.std(d[r]):.4f}", flush=True)
