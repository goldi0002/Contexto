"""Demo: a chatbot gets new intents over time (CLINC150: 150 intents, 10 domains), FixedMemoryClassifier learns them
one group at a time, one pass, with a hard memory cap, and is scored on ALL intents seen so far.

Sentences become 384-number vectors with the MiniLM encoder (downloaded once from HuggingFace, cached in data/text/).
Compared with: kNN storing every sentence, kNN storing a random subset of the same size as the colony, and a small
neural net fine-tuned on each new group (what usually happens without a replay buffer).

    python3 demo_intents.py                  # 3 class orders, memory cap 1500 vectors (10% of the 15,000 sentences)
    python3 demo_intents.py --cells 750
"""
import argparse
import json
import os
import urllib.request

import numpy as np

import benchmark_embeddings as B
import benchmark_quota as Q
from memory_classifier import FixedMemoryClassifier

URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"


def load():
    cache = os.path.join(B.DATA, "clinc150_minilm.npz")
    if not os.path.exists(cache):
        os.makedirs(B.DATA, exist_ok=True)
        d = json.loads(urllib.request.urlopen(URL, timeout=60).read())
        emb = B.embedder("minilm")
        names = sorted({y for _, y in d["train"]})
        ix = {n: i for i, n in enumerate(names)}
        out = {}
        for split in ("train", "val", "test"):
            out["X" + split] = emb([t for t, _ in d[split]])
            out["y" + split] = np.array([ix[y] for _, y in d[split]])
        np.savez(cache, **out)
    z = np.load(cache)
    unit = lambda X: X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    return [unit(z["X" + s]) if s else None for s in ("train",)] + [z["ytrain"], unit(z["Xval"]), z["yval"], unit(z["Xtest"]), z["ytest"]]


def km(A, ya, clf, seed):
    """per-class k-means centres, as many per class as the colony holds (offline, needs all sentences)"""
    rr = np.random.default_rng(seed + 5); Yc = clf.colony.Y[:clf.colony.n]; P, PY = [], []
    for k, c in enumerate(clf.classes_):
        G = Q.kmeans(A[ya == c], max(1, int((Yc == k).sum())), rr); P.append(G); PY += [c] * len(G)
    return np.vstack(P), np.array(PY)


def tuned(P, PY, Xv, yv, Xs):
    """kNN over stored vectors P with the best rule (k, metric or soft vote, as for the colony) chosen on validation."""
    rule = max(Q.RULES, key=lambda r: np.mean(Q.predict(P, PY, Xv, r, ncls=150) == yv))
    return Q.predict(P, PY, Xs, rule, ncls=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cells", type=int, default=1500); ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    Xtr, ytr, Xva, yva, Xte, yte = load()
    print(f"CLINC150: {len(Xtr)} train sentences, {len(Xte)} test, 150 intents arriving in 10 groups of 15; memory cap {a.cells} vectors\n")
    rows = {}
    for seed in range(a.seeds):
        r = np.random.default_rng(seed); order = r.permutation(150)
        groups = [order[i:i + 15] for i in range(0, 150, 15)]
        clf = FixedMemoryClassifier(max_cells=a.cells, seed=seed)
        mlp = B.SoftmaxMLP(Xtr.shape[1], 150, seed=seed)
        seen, SX, SY = [], [], []
        for g in groups:
            m = np.isin(ytr, g); X, y = Xtr[m], ytr[m]; seen += list(g); SX.append(X); SY.append(y)
            clf.partial_fit(X, list(y)); mlp.fit(X, y)
            sv = np.isin(yva, seen); clf.tune_temperature(Xva[sv], list(yva[sv]))
            s = np.isin(yte, seen); Xs, ys = Xte[s], yte[s]
            A, ya = np.vstack(SX), np.concatenate(SY)
            sub = np.random.default_rng(seed + 9).choice(len(A), min(clf.memory()["cells"], len(A)), replace=False)
            for name, p in (("colony (fixed memory)", np.array(clf.predict(Xs))), ("kNN, all sentences stored (tuned)", tuned(A, ya, Xva[sv], yva[sv], Xs)),
                            ("kNN, per-class k-means, same mem.", tuned(*km(A, ya, clf, seed), Xva[sv], yva[sv], Xs)),
                            ("kNN, random subset, same memory", tuned(A[sub], ya[sub], Xva[sv], yva[sv], Xs)),
                            ("small net, fine-tuned only", mlp.predict(Xs, seen))):
                rows.setdefault(name, []).append(float(np.mean(p == ys)))
        mem = clf.memory()["cells"]
    print("accuracy on all intents seen so far, after each group (mean of seeds), then final")
    n = len(groups)
    for name, v in rows.items():
        v = np.array(v).reshape(a.seeds, n)
        print(f"{name:36}" + " ".join(f"{x:.2f}" for x in v.mean(0)) + f"   final {v[:, -1].mean():.3f} +- {v[:, -1].std():.3f}")
    print(f"\ncolony stores {mem} vectors; kNN-all stores {len(Xtr)}")
