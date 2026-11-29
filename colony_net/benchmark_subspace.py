"""Subspace cells vs point cells vs kNN.

Part 1: 2-D spirals (a cell that is a short line segment can trace an arm).
Part 2: MNIST, blur+cosine+PCA30 distance. Settings were chosen on a validation
split; the official 10,000-image test set is scored once per row.

    python3 benchmark_subspace.py                 # 10,000 training images
    python3 benchmark_subspace.py --train 50000   # slower (~6 min)

"numbers stored" and "mults per query" count what each method must keep and
compute: a point cell stores d numbers, a subspace cell stores d + dirs*d.
"""
import argparse
import time

import numpy as np

import datasets as D
import metrics as M
import mnist
from baselines import knn_accuracy
from colony import Colony
from subspace import SubspaceColony

ap = argparse.ArgumentParser()
ap.add_argument("--train", type=int, default=10000)
ap.add_argument("--caps", type=int, nargs="+", default=None)
args = ap.parse_args()

print("== Part 1: two noisy spirals (2-D) ==")
Xtr, Ytr, Xte, Yte = D.split(*D.spirals(noise=0.03))
p = Colony(max_cells=400, vote_k=1).fit(Xtr, Ytr, epochs=15)
s = SubspaceColony(dirs=1, lam=0.2, r0=0.25, r_min=0.02, max_cells=400).fit(Xtr, Ytr, epochs=8)
print(f"point cells    : {p.n:4d} cells  test {p.accuracy(Xte, Yte):.3f}")
print(f"subspace cells : {s.n:4d} cells  test {s.accuracy(Xte, Yte):.3f}   (each cell is a short line segment)\n")

print(f"== Part 2: MNIST, {args.train} training images ==")
Xall, Yall, Xtest, Ytest = mnist.load()
idx = np.random.default_rng(0).permutation(60000)
tr, va = idx[:args.train], idx[50000:52000]
pre = lambda X: M.cosine(M.blur(X, 1.0))
f = M.compose(pre, M.PCA(30, 0.0).fit(pre(Xall[tr])))
A, V, T = f(Xall[tr]), f(Xall[va]), f(Xtest)
Y, Yv = Yall[tr], Yall[va]
d, m = A.shape[1], 8
caps = args.caps or ([500, 1000] if args.train <= 10000 else [1500, 4000])
print(f"{'method':32} {'val':>6} {'TEST':>6} {'numbers stored':>15} {'mults/query':>12} {'train':>7}")


def row(name, val, test, stored, train=""):
    print(f"{name:32} {val:6.3f} {test:6.3f} {stored:15,d} {stored:12,d} {train:>7}", flush=True)


row(f"kNN, all {len(A)} images", knn_accuracy(A, Y, V, Yv), knn_accuracy(A, Y, T, Ytest), len(A) * d)
for cap in caps + [c_ * (1 + m) for c_ in caps]:   # second group: same memory as the subspace rows
    t = time.time()
    c = Colony(r0=0.445, r_min=0.053, max_cells=cap, vote_k=1).fit(A, Y, epochs=3)
    row(f"point colony, {c.n} cells", c.accuracy(V, Yv), c.accuracy(T, Ytest), c.n * d, f"{time.time()-t:.0f}s")
for cap in caps:
    t = time.time()
    c = SubspaceColony(dirs=m, lam=0.03, max_cells=cap).fit(A, Y, epochs=5)
    row(f"subspace colony, {c.n} cells", c.accuracy(V, Yv), c.accuracy(T, Ytest), c.n * d * (1 + m), f"{time.time()-t:.0f}s")
