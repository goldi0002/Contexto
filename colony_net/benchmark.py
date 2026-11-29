"""Compare the colony with kNN and a normal backprop network."""
import time

import datasets as D
from baselines import MLP, knn_accuracy
from colony import Colony

try:
    import numpy  # noqa: F401
    HAVE_NP = True
except ImportError:
    HAVE_NP = False

TASKS = {
    "spirals, clean": D.spirals(noise=0.03),
    "spirals, noisy": D.spirals(noise=0.09),
    "checkerboard": D.checkerboard(800),
    "checkerboard, 8% label noise": D.checkerboard(800, noise=0.08),
}


def timed(f):
    t = time.time()
    r = f()
    return r, time.time() - t


print(f"{'task':32} {'colony':>8} {'kNN':>8} {'backprop':>9}   (test accuracy; cells, seconds)")
for name, (X, Y) in TASKS.items():
    Xtr, Ytr, Xte, Yte = D.split(X, Y)
    col, t1 = timed(lambda: Colony(max_cells=500).fit(Xtr, Ytr, epochs=15))
    knn = knn_accuracy(Xtr, Ytr, Xte, Yte)
    if HAVE_NP:
        mlp, t2 = timed(lambda: MLP(2, max(Y) + 1).fit(Xtr, Ytr))
        mlp_s = f"{mlp.accuracy(Xte, Yte):9.3f}"
    else:
        mlp_s = "     n/a"
    print(f"{name:32} {col.accuracy(Xte, Yte):8.3f} {knn:8.3f} {mlp_s}   "
          f"colony: {len(col.cells)} cells, {t1:.1f}s")

# ---- Learning a new class later (continual learning) ----------------------
print("\nContinual learning: 3-arm spiral. Learn arms 0+1 first, then ONLY arm 2.")
X, Y = D.spirals(n_per_arm=250, arms=3, noise=0.03)
Xtr, Ytr, Xte, Yte = D.split(X, Y)
old = lambda Xs, Ys: ([x for x, y in zip(Xs, Ys) if y < 2], [y for y in Ys if y < 2])
new = lambda Xs, Ys: ([x for x, y in zip(Xs, Ys) if y == 2], [y for y in Ys if y == 2])
(XtrA, YtrA), (XtrB, YtrB) = old(Xtr, Ytr), new(Xtr, Ytr)
(XteA, YteA), (XteB, YteB) = old(Xte, Yte), new(Xte, Yte)

col = Colony(max_cells=600).fit(XtrA, YtrA, epochs=15)
a0 = col.accuracy(XteA, YteA)
col.fit(XtrB, YtrB, epochs=15)
print(f"colony   : arms 0+1 before {a0:.3f} -> after learning arm 2 {col.accuracy(XteA, YteA):.3f}; "
      f"arm 2 {col.accuracy(XteB, YteB):.3f}")
if HAVE_NP:
    m = MLP(2, 3).fit(XtrA, YtrA)
    b0 = m.accuracy(XteA, YteA)
    m.fit(XtrB, YtrB, steps=1000)
    print(f"backprop : arms 0+1 before {b0:.3f} -> after learning arm 2 {m.accuracy(XteA, YteA):.3f}; "
          f"arm 2 {m.accuracy(XteB, YteB):.3f}   (fine-tuned on arm 2 only)")
