"""Does the colony beat kNN on MNIST?  (blur+cosine+PCA30 distance for all.)

Two ideas were tried on top of the earlier colony:
  * per-cell learned distance (Colony(adaptive=True)): no gain, 4x slower
  * the decision rule: let only the strongest cell decide (vote_k=1) instead of
    letting every nearby cell vote. This was the real bottleneck.

Settings were chosen on the 2,000-image validation split; the official test set
is scored once per row. Training set: 50,000 images.
"""
import time

import numpy as np

import metrics as M
import mnist
from baselines import knn_accuracy
from colony import Colony

Xall, Yall, Xte, Yte = mnist.load()
idx = np.random.default_rng(0).permutation(60000)
tr, va = idx[:50000], idx[50000:52000]
pre = lambda X: M.cosine(M.blur(X, 1.0))
f = M.compose(pre, M.PCA(30, 0.0).fit(pre(Xall[tr])))
A, V, T = f(Xall[tr]), f(Xall[va]), f(Xte)
Y, Yv = Yall[tr], Yall[va]
print(f"{'method':46} {'val':>6} {'TEST':>6}  memory", flush=True)


def row(name, val, test, mem, extra=""):
    print(f"{name:46} {val:6.3f} {test:6.3f}  {mem}{extra}", flush=True)


for n in (20000, 50000):
    row(f"kNN storing {n} images", knn_accuracy(A[:n], Y[:n], V, Yv), knn_accuracy(A[:n], Y[:n], T, Yte), f"{n} images")
for cap, k in ((20000, None), (20000, 1), (50000, 1)):
    t = time.time()
    c = Colony(r0=0.445, r_min=0.053, max_cells=cap, vote_k=k).fit(A, Y, epochs=3)
    rule = "all cells vote" if k is None else "strongest cell decides"
    row(f"colony, {rule}", c.accuracy(V, Yv), c.accuracy(T, Yte), f"{c.n} cells", f"  ({time.time()-t:.0f}s)")
