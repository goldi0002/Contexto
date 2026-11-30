"""A real-world-style test: a topic classifier that meets new topics over time (20 Newsgroups, long noisy posts).

20 newsgroups arrive in 5 groups of 4 topics, each group learned in one pass, scored on all topics seen so far (single head).
Posts are turned into 384 numbers with MiniLM (first 128 tokens, downloaded from HuggingFace, cached in data/text/).
Colony = FixedMemoryClassifier with a hard cap of M vectors. Baselines: kNN storing every post, kNN on a random subset of the
same size, kNN on per-class k-means centres (same per-class counts, offline), and a small net fine-tuned on each group and with a
200-post replay buffer. The decision rule (k or soft temperature) of every kNN and the colony temperature are tuned on a
validation split of the training posts; test = the official test split, 3 class orders.

    OMP_NUM_THREADS=2 python3 benchmark_newsgroups.py --cells 200
"""
import argparse
import json
import os
import urllib.request

import numpy as np

import benchmark_embeddings as B
import benchmark_quota as Q
from memory_classifier import FixedMemoryClassifier

BASE = "https://huggingface.co/datasets/SetFit/20_newsgroups/resolve/main/"


def load():
    cache = os.path.join(B.DATA, "newsgroups_minilm.npz")
    if not os.path.exists(cache):
        os.makedirs(B.DATA, exist_ok=True)
        emb = B.embedder("minilm")
        out = {}
        for split in ("train", "test"):
            rows = [json.loads(x) for x in urllib.request.urlopen(BASE + split + ".jsonl", timeout=120).read().decode().splitlines()]
            out["X" + split] = emb([r["text"][:2000] for r in rows])
            out["y" + split] = np.array([int(r["label"]) for r in rows])
        np.savez(cache, **out)
    z = np.load(cache)
    unit = lambda X: X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    return unit(z["Xtrain"]), z["ytrain"], unit(z["Xtest"]), z["ytest"]


def tuned(P, PY, Xv, yv, Xs):
    rule = max(Q.RULES, key=lambda r: np.mean(Q.predict(P, PY, Xv, r, ncls=20) == yv))
    return Q.predict(P, PY, Xs, rule, ncls=20)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cells", type=int, default=200); ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    Xtr, ytr, Xte, yte = load()
    print(f"20 Newsgroups: {len(Xtr)} train posts, {len(Xte)} test, 20 topics in 5 groups of 4; colony memory cap {a.cells} vectors\n")
    rows = {}
    for seed in range(a.seeds):
        r = np.random.default_rng(seed); order = r.permutation(20)
        fit_idx, val_idx = B.split(Xtr, ytr, seed)
        groups = [order[i:i + 4] for i in range(0, 20, 4)]
        clf = FixedMemoryClassifier(max_cells=a.cells, seed=seed)
        mlp_ft, mlp_rp = B.SoftmaxMLP(384, 20, seed=seed), B.SoftmaxMLP(384, 20, seed=seed)
        seen, SX, SY, bx, by = [], [], [], [], []
        for g in groups:
            m = fit_idx[np.isin(ytr[fit_idx], g)]; X, y = Xtr[m], ytr[m]; seen += list(g); SX.append(X); SY.append(y)
            clf.partial_fit(X, list(y)); mlp_ft.fit(X, y)
            k = max(1, 200 // len(seen))
            keep = {c: [i for i, lab in enumerate(by) if lab == c][:k] for c in set(by)}
            bx = [bx[i] for c in keep for i in keep[c]]; by = [by[i] for c in keep for i in keep[c]]
            for c in g:
                ids = np.nonzero(y == c)[0][:k]; bx += [X[i] for i in ids]; by += [c] * len(ids)
            mlp_rp.fit(np.vstack([X] + [np.array(bx)]), np.concatenate([y, np.array(by)]))
            vm = np.isin(ytr[val_idx], seen); Xv, yv = Xtr[val_idx][vm], ytr[val_idx][vm]
            clf.tune_temperature(Xv, list(yv))
            s = np.isin(yte, seen); Xs, ys = Xte[s], yte[s]
            A, ya = np.vstack(SX), np.concatenate(SY)
            rr = np.random.default_rng(seed + 9); n = clf.memory()["cells"]
            sub = rr.choice(len(A), min(n, len(A)), replace=False)
            Yc = clf.colony.Y[:clf.colony.n]; P, PY, K, KY = [], [], [], []
            for kk, c in enumerate(clf.classes_):
                k = max(1, int((Yc == kk).sum()))
                G = Q.kmeans(A[ya == c], k, rr); P.append(G); PY += [c] * len(G)
                Gc = Q.coreset(A[ya == c], k, rr); K.append(Gc); KY += [c] * len(Gc)
            for name, p in (("colony (fixed memory)", np.array(clf.predict(Xs))),
                            ("kNN, all posts stored", tuned(A, ya, Xv, yv, Xs)),
                            ("kNN, per-class k-means, same mem.", tuned(np.vstack(P), np.array(PY), Xv, yv, Xs)),
                            ("kNN, per-class coreset, same mem.", tuned(np.vstack(K), np.array(KY), Xv, yv, Xs)),
                            ("kNN, random subset, same memory", tuned(A[sub], ya[sub], Xv, yv, Xs)),
                            ("small net + replay of 200", mlp_rp.predict(Xs, seen)),
                            ("small net, fine-tuned only", mlp_ft.predict(Xs, seen))):
                rows.setdefault(name, []).append(float(np.mean(p == ys)))
        mem = clf.memory()["cells"]
    n = len(groups)
    print("accuracy on all topics seen so far after each group (mean of seeds), then final")
    for name, v in rows.items():
        v = np.array(v).reshape(a.seeds, n)
        print(f"{name:36}" + " ".join(f"{x:.3f}" for x in v.mean(0)) + f"   final {v[:, -1].mean():.3f} +- {v[:, -1].std():.3f}")
    print(f"\ncolony stores {mem} vectors; kNN-all stores about {int(len(Xtr) * 0.85)}")
