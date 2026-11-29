"""MNIST: 70,000 real handwritten digits. Settings were tuned on a 10,000-image
slice with a 2,000-image validation split; the official 10,000-image test set is
scored once, at the end.

    python3 benchmark_mnist.py            # 50,000 training images
    python3 benchmark_mnist.py --train 10000   # quicker
"""
import argparse
import time

import numpy as np

import mnist
from baselines import MLP, knn_accuracy
from colony import Colony
from layered import LayeredColony, Sensor

ap = argparse.ArgumentParser()
ap.add_argument("--train", type=int, default=50000)
ap.add_argument("--cells", type=int, default=8000)
args = ap.parse_args()

Xall, Yall, Xte, Yte = mnist.load()
idx = np.random.default_rng(0).permutation(60000)
tr, va = idx[:args.train], idx[50000:52000]       # validation never overlaps training
Xtr, Ytr, Xva, Yva = Xall[tr], Yall[tr], Xall[va], Yall[va]
print(f"MNIST: {len(Xtr)} train / {len(Xva)} validation / {len(Xte)} test. Chance = 0.10\n", flush=True)


def run(name, fit, predict_acc):
    t = time.time()
    m = fit()
    el = time.time() - t
    print(f"{name:40} val {predict_acc(m, Xva, Yva):.3f}   TEST {predict_acc(m, Xte, Yte):.3f}   (train {el:.0f}s)", flush=True)
    return m


acc = lambda m, X, Y: m.accuracy(list(X) if isinstance(m, LayeredColony) else X, Y)

print(f"{'kNN (k=5)':40} val {knn_accuracy(Xtr, Ytr, Xva, Yva):.3f}   TEST {knn_accuracy(Xtr, Ytr, Xte, Yte):.3f}", flush=True)
run("backprop MLP (784-128-128-10)", lambda: MLP(784, 10, hidden=128).fit(Xtr, Ytr, steps=6000, lr=0.002, batch=256), acc)
run("flat colony (raw pixels)", lambda: Colony(r0=4.0, r_min=0.5, max_cells=args.cells).fit(Xtr, Ytr, epochs=3), acc)
lc = run("layered colony (5x5 patches, 2x2 regions)", lambda: LayeredColony(
    patcher=mnist.patches, regions=mnist.grid_regions(2), sensor=Sensor(r=1.5, novelty=0.5, max_cells=150),
    head=Colony(r0=3.0, r_min=0.5, max_cells=args.cells), selection="anova", max_features=300,
    sensor_images=1000).fit(list(Xtr), list(Ytr), epochs=3), acc)
print(f"  layered: {lc.sensor.n} sensor cells, {len(lc.keep)} features kept, {lc.head.n} decision cells")
