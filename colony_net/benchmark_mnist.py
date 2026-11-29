"""MNIST: colony (best setup found) vs kNN and a backprop network.

Distance measure for colony and kNN: blur + cosine + PCA30 (see metrics.py).
Settings were chosen on a 2,000-image validation split; the official 10,000-image
test set is scored once per row.

    python3 benchmark_mnist.py                 # 50,000 training images (~3 min)
    python3 benchmark_mnist.py --train 10000   # quicker
"""
import argparse
import time

import numpy as np

import metrics as M
import mnist
from baselines import MLP, knn_accuracy
from colony import Colony

ap = argparse.ArgumentParser()
ap.add_argument("--train", type=int, default=50000)
ap.add_argument("--cells", type=int, default=20000)
args = ap.parse_args()

Xall, Yall, Xte, Yte = mnist.load()
idx = np.random.default_rng(0).permutation(60000)
tr, va = idx[:args.train], idx[50000:52000]            # validation never overlaps training
pre = lambda X: M.cosine(M.blur(X, 1.0))
f = M.compose(pre, M.PCA(30, 0.0).fit(pre(Xall[tr])))  # fitted on training images only
A, V, T = f(Xall[tr]), f(Xall[va]), f(Xte)
Y, Yv = Yall[tr], Yall[va]
print(f"MNIST: {len(A)} train / {len(V)} validation / {len(T)} test\n")
print(f"{'method':44} {'val':>6} {'TEST':>6}  memory / time", flush=True)


def row(name, val, test, note):
    print(f"{name:44} {val:6.3f} {test:6.3f}  {note}", flush=True)


n = min(args.cells, len(A))
row(f"kNN, {n} images", knn_accuracy(A[:n], Y[:n], V, Yv), knn_accuracy(A[:n], Y[:n], T, Yte), f"{n} images")
row(f"kNN, all {len(A)} images", knn_accuracy(A, Y, V, Yv), knn_accuracy(A, Y, T, Yte), f"{len(A)} images")
t = time.time()
c = Colony(r0=0.445, r_min=0.053, max_cells=args.cells, vote_k=1).fit(A, Y, epochs=3)
row("colony (strongest cell decides)", c.accuracy(V, Yv), c.accuracy(T, Yte), f"{c.n} cells, {time.time()-t:.0f}s")
t = time.time()
m = MLP(784, 10, hidden=128).fit(Xall[tr], Y, steps=6000, lr=0.002, batch=256)
row("backprop MLP (784-128-128-10)", m.accuracy(Xall[va], Yv), m.accuracy(Xte, Yte), f"{time.time()-t:.0f}s")
