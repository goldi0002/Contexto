import time

import sequences as S
from baselines import MLP, knn_accuracy
from colony import Colony
from layered import LayeredColony

Xtr, Ytr = S.make(300, seed=1)
Xte, Yte = S.make(600, seed=2)
print("Task: 20-bit sequences. Class 0 = no motif, class 1 = contains 11011, class 2 = contains 01110")
print(f"Train {len(Xtr)} / test {len(Xte)} sequences. Chance = 0.333\n")

t = time.time()
lc = LayeredColony().fit(Xtr, Ytr)
print(f"layered colony : {lc.accuracy(Xte, Yte):.3f}   ({time.time()-t:.1f}s, "
      f"{len(lc.sensor.cells)} sensor cells -> {len(lc.keep)} survived)")
print("  surviving patterns:", [''.join(str(round(v)) for v in p) for p in lc.discovered()])
flat = Colony(r0=2.0, r_min=0.3, max_cells=600).fit(Xtr, Ytr, epochs=15)
print(f"flat colony    (radius tuned for 20 dims): {flat.accuracy(Xte, Yte):.3f}")
print(f"kNN (k=5)      : {knn_accuracy(Xtr, Ytr, Xte, Yte):.3f}")
try:
    print(f"backprop MLP   : {MLP(20, 3, hidden=64).fit(Xtr, Ytr, steps=4000).accuracy(Xte, Yte):.3f}")
except ImportError:
    print("backprop MLP   : n/a (numpy missing)")
