# Colony network

A classifier built from living cells instead of layers. No weight matrices,
no backpropagation, no gradients. See the docstring in `colony.py` for the
rules: **birth, contact, mitosis, death**.

## Run

    cd colony_net
    python3 benchmark.py     # compares with kNN and a normal backprop network
    python3 -m pytest -q

Core code is standard library only. The backprop baseline needs numpy and is
skipped if numpy is missing.

## Results (test accuracy, one run, seed fixed)

| task | colony | kNN | backprop |
|---|---|---|---|
| spirals, clean | 0.994 | 1.000 | 0.994 |
| spirals, noisy | 0.844 | 0.869 | 0.850 |
| checkerboard | 0.906 | 0.903 | 0.925 |
| checkerboard, 8% label noise | 0.769 | 0.806 | 0.738 |

It is competitive, not better. It trains in about a second on these tasks.
Its real strength is **learning a new class later**: after learning spiral arms
0+1, then training only on arm 2, the colony keeps 0.944 on arms 0+1 while the
backprop network falls to 0.071 (catastrophic forgetting).

## Honest caveats

- The idea is new in how the pieces are combined (energy, mitosis, border-
  respecting birth), but it is related to older ideas: radial basis networks,
  Reduced Coulomb Energy networks and growing neural gas.
- Only tested on small 2-D problems. High-dimensional data (images) would need
  a better distance measure than plain Euclidean.
- Numbers come from a single seed and are not a rigorous benchmark.
