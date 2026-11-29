"""Real data: 1797 handwritten 8x8 digits. Settings were tuned on the validation
split only; the test split is scored once."""
import time

import digits as G
from baselines import MLP, knn_accuracy
from colony import Colony
from layered import LayeredColony, Sensor

X, Y = G.load()
(Xtr, Ytr), (Xva, Yva), (Xte, Yte) = G.split3(X, Y)
print(f"digits: {len(Xtr)} train / {len(Xva)} validation / {len(Xte)} test. Chance = 0.10\n")


def run(name, make):
    t = time.time()
    m = make()
    print(f"{name:34} val {m.accuracy(Xva, Yva):.3f}   TEST {m.accuracy(Xte, Yte):.3f}   ({time.time()-t:.0f}s)", flush=True)
    return m


run("flat colony (64 pixels)", lambda: Colony(r0=2.0, r_min=0.2, max_cells=800).fit(Xtr, Ytr, epochs=10))
def layered(parts):
    return lambda: LayeredColony(
        patcher=lambda img: G.patches2d(img, 3), regions=G.grid_regions(6, parts) if parts > 1 else None,
        sensor=Sensor(r=0.8, novelty=0.5, max_cells=80),
        head=Colony(r0=1.5, r_min=0.2, max_cells=800), selection="anova",
        max_features=150).fit(Xtr, Ytr, epochs=8)


run("layered colony, whole-image pooling", layered(1))
lc = run("layered colony, 3x3 region pooling", layered(3))
print(f"  region-pooled: {lc.sensor.n} sensor cells, {len(lc.keep)} features kept")
print(f"{'kNN (k=5)':34} val {knn_accuracy(Xtr, Ytr, Xva, Yva):.3f}   TEST {knn_accuracy(Xtr, Ytr, Xte, Yte):.3f}")
try:
    run("backprop MLP (64-64-64-10)", lambda: MLP(64, 10, hidden=64).fit(Xtr, Ytr, steps=3000))
except ImportError:
    print("backprop MLP: n/a (numpy missing)")
