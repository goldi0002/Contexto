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

## Layered colony (`layered.py`)

Two colonies stacked, with a selection step between them:

1. **Sensor colony (unsupervised).** Slides a window over a sequence and grows a
   cell for every local pattern it does not recognise. The same cells are reused
   at every position, so patterns are found wherever they occur.
2. **Selection.** A sensor cell survives only if it is common enough and its
   presence almost always goes with one class. Noise cells die.
3. **Decision colony (supervised).** The normal `Colony` classifies using only
   the surviving features.

    python3 benchmark_layers.py

Task: 20-bit sequences. Class 0 has no motif, class 1 contains `11011`, class 2
contains `01110`, anywhere in the sequence. 300 training, 600 test sequences.

| method | test accuracy |
|---|---|
| layered colony | 1.000 (32 sensor cells, 2 survived: exactly the two motifs) |
| flat colony (radius tuned) | 0.410 |
| kNN | 0.572 |
| backprop MLP (64 hidden) | 0.503 |

Across 5 other seeds the layered colony scored 0.993 to 1.000.

**Caveats.** The task was chosen so that reusing local feature detectors helps;
it is the same idea as a convolutional network (shared local filters plus
pooling), and a small CNN would solve it too. I did not compare against a CNN.
The selection step only keeps features that are individually predictive, so it
cannot find features that matter only in combination (for example XOR of two
motifs). Only tested on synthetic binary sequences.

## Real data: handwritten digits (`benchmark_digits.py`)

1797 real 8x8 digit images (public scikit-learn copy of the UCI dataset, in
`data/`). Split 1000 train / 300 validation / 497 test. Settings were chosen on
the validation split; the test split was scored once.

| method | test accuracy | time |
|---|---|---|
| kNN (k=5) | 0.986 | instant |
| backprop MLP | 0.958 | 8 s |
| flat colony (64 pixels) | 0.956 | 52 s |
| layered colony (3x3 patches) | 0.897 | 53 s |

**What this shows.**
- The flat colony matches a small backprop network on real images, but is much
  slower and is beaten by plain kNN.
- The layered colony is *worse* than the flat one here. Layering helped on the
  motif task because a pattern's presence anywhere was the signal. For digits,
  position matters, and max-pooling over positions throws that away. Selecting
  features by ANOVA and using fixed 3x3 patches is a poor fit.
- Layers are not automatically better; they help only when the structure of
  the data matches what the layers assume.
- Training is slow (about 50 s) because every cell is checked for every sample
  in pure Python, and the flat colony hit its 800-cell cap.

Single run, one split, one seed.
