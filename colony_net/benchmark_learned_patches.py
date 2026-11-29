"""Colony on LEARNED patch features (learned_patches.py) vs raw pixels vs hand-built blur+cosine+PCA30.

Protocol: 10,000 training images (permutation rng(0)), hyperparameters chosen on the
2,000-image validation split idx[50000:52000]; test set scored once per final config.

    python3 benchmark_learned_patches.py --stage features   # kNN-on-validation sweep of feature settings
    python3 benchmark_learned_patches.py --stage colony     # tune colony r0/r_min on validation, then score test
"""
import argparse
import itertools
import time

import numpy as np

import metrics as M
import mnist
from baselines import knn_accuracy
from colony import Colony
from learned_patches import PatchDictionary

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="colony")
ap.add_argument("--train", type=int, default=10000)
ap.add_argument("--k", type=int, default=6)
ap.add_argument("--K", type=int, default=200)
ap.add_argument("--grid", type=int, default=3)
ap.add_argument("--pool", default="max")
ap.add_argument("--alpha", type=float, default=0.5)
ap.add_argument("--mode", default="kmeans")
ap.add_argument("--pca", type=int, default=0, help="0 = no PCA")
ap.add_argument("--ref", default="both", help="both|none|raw|hand")
ap.add_argument("--r0", default="0.3,0.45,0.6")
ap.add_argument("--rmin", default="0.03,0.06")
args = ap.parse_args()

Xall, Yall, Xte, Yte = mnist.load()
idx = np.random.default_rng(0).permutation(60000)
tr, va = idx[:args.train], idx[50000:52000]
Y, Yv = Yall[tr], Yall[va]


def colony_fit(A, V, r0, rmin):
    return Colony(r0=r0, r_min=rmin, max_cells=5000, vote_k=1).fit(A, Y, epochs=3)


def tune(A, V, name, T=None):
    """Grid over r0/r_min on validation; then score test once for the best."""
    best = (-1, None)
    for r0, rm in itertools.product([float(v) for v in args.r0.split(",")], [float(v) for v in args.rmin.split(",")]):
        t = time.time()
        c = colony_fit(A, V, r0, rm)
        va_acc = c.accuracy(V, Yv)
        print(f"  {name} r0={r0} r_min={rm}: val {va_acc:.4f} cells {c.n} {time.time()-t:.0f}s", flush=True)
        if va_acc > best[0]:
            best = (va_acc, (r0, rm))
    r0, rm = best[1]
    c = colony_fit(A, V, r0, rm)
    return best[0], c.accuracy(T, Yte), r0, rm


if args.stage == "features":
    for kw in [dict(k=5), dict(k=6), dict(k=7), dict(k=6, K=400), dict(k=6, K=100), dict(k=6, grid=2), dict(k=6, grid=4),
               dict(k=6, alpha=1.0), dict(k=6, alpha=0.25), dict(k=6, pool="sum"), dict(k=6, mode="growth")]:
        cfg = dict(K=args.K, grid=args.grid, pool=args.pool, alpha=args.alpha, mode=args.mode)
        cfg.update(kw)
        t = time.time()
        d = PatchDictionary(**cfg).fit(Xall[tr])
        A, V = d.encode(Xall[tr]), d.encode(Xall[va])
        f = M.cosine
        print(f"{kw}: dim {A.shape[1]} knn val {knn_accuracy(f(A), Y, f(V), Yv):.4f} ({time.time()-t:.0f}s)", flush=True)
    raise SystemExit

# ---- colony stage ----
print(f"MNIST {len(tr)} train / {len(va)} val / {len(Xte)} test; learned features: "
      f"k={args.k} K={args.K} grid={args.grid} pool={args.pool} alpha={args.alpha} mode={args.mode} pca={args.pca}\n", flush=True)
rows = []

# no-features floor: raw pixels, cosine only
if args.ref in ("both", "raw"):
    A, V, T = M.cosine(Xall[tr]), M.cosine(Xall[va]), M.cosine(Xte)
    rows.append(("raw pixels + cosine", 784, 0.0, *tune(A, V, "raw", T)))

# hand-built reference
if args.ref in ("both", "hand"):
    pre = lambda X: M.cosine(M.blur(X, 1.0))
    f = M.compose(pre, M.PCA(30).fit(pre(Xall[tr])))
    A, V, T = f(Xall[tr]), f(Xall[va]), f(Xte)
    c = colony_fit(A, V, 0.445, 0.053)
    rows.append(("hand-built blur+cos+PCA30", 30, 0.0, c.accuracy(V, Yv), c.accuracy(T, Yte), 0.445, 0.053))

# learned
t = time.time()
d = PatchDictionary(k=args.k, K=args.K, grid=args.grid, pool=args.pool, alpha=args.alpha, mode=args.mode).fit(Xall[tr])
tfit = time.time() - t
L, LV, LT = d.encode(Xall[tr]), d.encode(Xall[va]), d.encode(Xte)
dim = L.shape[1]
if args.pca:
    f = M.compose(M.cosine, M.PCA(args.pca).fit(M.cosine(L)), M.cosine)
else:
    f = M.cosine
A, V, T = f(L), f(LV), f(LT)
print(f"learned feature dim {dim}, dictionary learning {tfit:.1f}s", flush=True)
rows.append((f"learned patches (k{args.k} K{args.K} g{args.grid} {args.pool})" + (f" +PCA{args.pca}" if args.pca else ""),
             A.shape[1], tfit, *tune(A, V, "learned", T)))

print(f"\n{'method':50} {'dim':>5} {'feat s':>7} {'val':>6} {'TEST':>6}  r0/r_min")
for n, dm, tf, v, te, r0, rm in rows:
    print(f"{n:50} {dm:5d} {tf:7.1f} {v:6.3f} {te:6.3f}  {r0}/{rm}")
