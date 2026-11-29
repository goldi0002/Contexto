"""Fast colony: how much faster, and what does it cost in accuracy?

Trains one point colony on MNIST (blur+cosine+PCA30, 50,000 images), then answers
the whole 10,000-image test set two ways: exhaustively (compare with every cell)
and with FastColony (route to a few regions first). Speed is single-query latency,
the online case, on one CPU thread.

    python3 benchmark_fast.py          # ~3 min
"""
import argparse
import time

import numpy as np

import metrics as M
import mnist
from colony import Colony
from fast import FastColony

ap = argparse.ArgumentParser()
ap.add_argument("--cells", type=int, default=20000)
args = ap.parse_args()

Xall, Yall, Xte, Yte = mnist.load()
idx = np.random.default_rng(0).permutation(60000)
tr = idx[:50000]
pre = lambda X: M.cosine(M.blur(X, 1.0))
f = M.compose(pre, M.PCA(30, 0.0).fit(pre(Xall[tr])))
A, T = f(Xall[tr]), f(Xte).astype(np.float32)
c = Colony(r0=0.445, r_min=0.053, max_cells=args.cells, vote_k=1).fit(A, Yall[tr], epochs=3)
print(f"colony: {c.n} cells; test set {len(T)} images\n")

t = time.time()
exact = np.array([c.predict(x) for x in T[:2000]])          # single-query latency on 2,000 queries
base_ms = 1000 * (time.time() - t) / 2000
exact_all = np.array(c.predict_many(T))
base_acc = float(np.mean(exact_all == Yte))
print(f"{'method':32} {'test acc':>9} {'agrees':>8} {'ms/query':>9} {'speedup':>8}")
print(f"{'exhaustive (every cell)':32} {base_acc:9.4f} {'-':>8} {base_ms:9.3f} {'1x':>8}")
for probe in (1, 2, 3, 5, 8, 12):
    fc = FastColony(c, probe=probe)
    t = time.time()
    out = np.array(fc.predict_many(T))
    ms = 1000 * (time.time() - t) / len(T)
    print(f"{f'fast, {fc.n_regions} regions, probe {probe}':32} {np.mean(out == Yte):9.4f} "
          f"{np.mean(out == exact_all):8.4f} {ms:9.3f} {base_ms / ms:7.0f}x", flush=True)
