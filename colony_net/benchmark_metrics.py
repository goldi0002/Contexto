"""MNIST with different distance measures (see metrics.py).

Measure and settings were chosen on a 10,000-image slice with a 2,000-image
validation split. Final run: 50,000 training images, official 10,000 test set
scored once. Transforms are fitted on training images only.
"""
import time

import numpy as np

import metrics as M
import mnist
from baselines import MLP, knn_accuracy
from colony import Colony

Xall, Yall, Xte, Yte = mnist.load()
idx = np.random.default_rng(0).permutation(60000)
tr, va = idx[:50000], idx[50000:52000]
Xtr, Ytr, Xva, Yva = Xall[tr], Yall[tr], Xall[va], Yall[va]
print(f"MNIST: {len(Xtr)} train / {len(Xva)} validation / {len(Xte)} test\n", flush=True)


def colony_run(name, f, cap, r0, r_min):
    A, V, T = f(Xtr), f(Xva), f(Xte)
    t = time.time()
    c = Colony(r0=r0, r_min=r_min, max_cells=cap).fit(A, Ytr, epochs=3)
    el = time.time() - t
    print(f"{name:42} val {c.accuracy(V, Yva):.3f}   TEST {c.accuracy(T, Yte):.3f}   ({el:.0f}s, {c.n} cells)", flush=True)


pre = lambda X: M.cosine(M.blur(X, 1.0))
pca = M.PCA(30, 0.0).fit(pre(Xtr))
metric = M.compose(pre, pca)

colony_run("colony, plain Euclidean on pixels", lambda X: X, 8000, 4.0, 0.5)
colony_run("colony, blur+cosine+PCA30", metric, 8000, 0.445, 0.053)
colony_run("colony, blur+cosine+PCA30, 20000 cells", metric, 20000, 0.445, 0.053)

A, V, T = metric(Xtr), metric(Xva), metric(Xte)
print(f"{'kNN, plain Euclidean':42} val {knn_accuracy(Xtr, Ytr, Xva, Yva):.3f}   TEST {knn_accuracy(Xtr, Ytr, Xte, Yte):.3f}", flush=True)
print(f"{'kNN, blur+cosine+PCA30':42} val {knn_accuracy(A, Ytr, V, Yva):.3f}   TEST {knn_accuracy(A, Ytr, T, Yte):.3f}", flush=True)
t = time.time()
m = MLP(784, 10, hidden=128).fit(Xtr, Ytr, steps=6000, lr=0.002, batch=256)
print(f"{'backprop MLP (784-128-128-10)':42} val {m.accuracy(Xva, Yva):.3f}   TEST {m.accuracy(Xte, Yte):.3f}   ({time.time()-t:.0f}s)", flush=True)
