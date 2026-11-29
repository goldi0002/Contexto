"""Faster training: compare each sample only with cells in its nearby regions.

Trains the same 20,000-cell colony on MNIST (blur+cosine+PCA30, 50,000 images)
three ways and reports accuracy and wall-clock time. Routed training builds a
region index over the cells (rebuilt as the colony grows) and, for each sample,
looks only at the cells in its closest `probe` regions plus cells born since the
last rebuild.

    python3 benchmark_training.py          # ~3 min
"""
import time

import numpy as np

import metrics as M
import mnist
from colony import Colony

Xall, Yall, Xte, Yte = mnist.load()
idx = np.random.default_rng(0).permutation(60000)
tr, va = idx[:50000], idx[50000:52000]
pre = lambda X: M.cosine(M.blur(X, 1.0))
f = M.compose(pre, M.PCA(30, 0.0).fit(pre(Xall[tr])))
A, V, T = f(Xall[tr]), f(Xall[va]), f(Xte)
Y, Yv = Yall[tr], Yall[va]
print(f"{'training':28} {'cells':>6} {'val':>7} {'TEST':>7} {'time':>6} {'speedup':>8}")
base = None
for name, kw in [("exhaustive", {}), ("routed, probe 5", dict(route=True, probe=5)),
                 ("routed, probe 3", dict(route=True, probe=3))]:
    t = time.time()
    c = Colony(r0=0.445, r_min=0.053, max_cells=20000, vote_k=1, **kw).fit(A, Y, epochs=3)
    el = time.time() - t
    base = base or el
    print(f"{name:28} {c.n:6d} {c.accuracy(V, Yv):7.4f} {c.accuracy(T, Yte):7.4f} {el:5.0f}s {base / el:7.1f}x", flush=True)
