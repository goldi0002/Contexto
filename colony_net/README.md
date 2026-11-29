# Colony network

A classifier built from living cells instead of layers. No weight matrices,
no backpropagation, no gradients. See the docstring in `colony.py` for the
rules: **birth, contact, mitosis, death**.

## Run

    cd colony_net
    python3 benchmark.py     # compares with kNN and a normal backprop network
    python3 -m pytest -q

Needs numpy (`pip install -r requirements.txt`). Cells are stored in numpy
arrays so each sample is compared with all cells at once.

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
| backprop MLP | 0.958 | 6 s |
| flat colony (64 pixels) | 0.956 | 2 s |
| layered colony, region pooling (3x3 regions) | 0.954 | 3 s |
| layered colony, whole-image pooling | 0.913 | 3 s |

**What this shows.**
- Pooling over the whole image throws away *where* a pattern occurs, which
  matters for digits. Pooling inside a 3x3 grid of regions keeps that and lifts
  the layered colony from 0.913 to 0.954, level with the flat colony and the
  backprop network.
- kNN still wins on this small, easy dataset.
- The motif task needs the opposite (one region = "anywhere"). The `regions`
  option covers both.
- The settings grid on validation showed the same trend: 1 region about 0.90-0.92,
  4 regions about 0.95-0.96, 9 regions about 0.93-0.97.

Single run, one split, one seed.

## Speed

Cells now live in numpy arrays and each sample is compared with all cells in one
operation. Accuracy is unchanged. Wall-clock time:

| job | before | after |
|---|---|---|
| flat colony on digits (800 cells) | 52 s | 2 s |
| layered colony on digits | 53 s | 3 s |
| checkerboard (8% noise) | 1.5 s | 0.5 s |
| motif task, layered | 1.1 s | 0.3 s |

## MNIST (`benchmark_mnist.py`)

70,000 real 28x28 handwritten digits, downloaded on first run into `data/mnist/`
(git-ignored). Settings were tuned on a 10,000-image slice with a separate
2,000-image validation split; the official 10,000-image test set was scored once.
Final run: 50,000 training images.

| method | test accuracy | train time |
|---|---|---|
| backprop MLP (784-128-128-10) | 0.978 | 24 s |
| kNN (k=5) | 0.968 | none |
| layered colony (5x5 patches, 2x2 regions) | 0.891 | 170 s |
| flat colony (raw pixels) | 0.860 | 252 s |

**Honest reading.**
- At this scale the colonies are clearly worse than both baselines: about 9 and
  12 points below the backprop network. They do not scale well to 784-dimensional
  images.
- The layered design still helps: +3 points over the flat colony and faster to
  train, because its decision cells work on 300 features instead of 784 pixels.
- Both hit the 8,000-cell cap. More cells would likely help but cost more time.
- Euclidean distance on raw pixels is a weak measure for images; that is the
  main limitation, as noted earlier.
- Tuning was light (about 14 configurations on a small slice). A larger sensor
  radius collapsed the sensor to a single cell (accuracy 0.12-0.24), so the
  sensor's radius matters a lot.

Also in this round: the birth step now uses cached cell norms instead of copying
all enemy cells, making training about 5x faster on 784-dimensional data. Accuracy
on the earlier benchmarks is unchanged.

## Different distance measures (`metrics.py`, `benchmark_metrics.py`)

The colony judges "how close" with Euclidean distance. Rather than change the
colony, each measure is a transform applied to the inputs first:

- **blur**: Gaussian smoothing, so small shifts and thickness changes barely matter
- **cosine**: scale each image to length 1, so only the *shape* of the ink counts
- **PCA**: keep only the main directions along which digits vary

Search on a 10,000-image slice (validation accuracy, colony capped at 3,000 cells):

| measure | colony | kNN |
|---|---|---|
| plain pixels | 0.885 | 0.949 |
| cosine alone | 0.860 | 0.956 |
| blur | 0.902 | 0.962 |
| PCA 50 | 0.913 | 0.960 |
| blur + cosine + PCA 50 | 0.923 | 0.966 |

Final run on 50,000 training images, official test set scored once:

| method | test accuracy | train time |
|---|---|---|
| backprop MLP | 0.978 | 24 s |
| kNN, blur+cosine+PCA30 | 0.976 | none |
| kNN, plain pixels | 0.968 | none |
| **colony, blur+cosine+PCA30, 20,000 cells** | **0.944** | 66 s |
| colony, blur+cosine+PCA30, 8,000 cells | 0.895 | 53 s |
| colony, plain pixels, 8,000 cells | 0.860 | 254 s |

**What this shows.**
- A better distance measure took the colony from 0.860 to 0.895 with the same
  8,000 cells, and made training about 5x faster, because the vectors have 30
  numbers instead of 784.
- The bigger gain came from allowing more cells: 20,000 cells reached 0.944.
  On MNIST the colony was limited mostly by its cell cap, not only by the metric.
- It is still behind kNN (0.976) and the backprop network (0.978), and it needs
  20,000 cells where kNN simply stores the 50,000 images. A colony is effectively
  a compressed, self-organising version of nearest-neighbour memory.
- Cosine alone made the colony worse (0.860 vs 0.885); it only helped in
  combination with blur and PCA.
- The cell cap of 20,000 was not tuned, and results are from one split and seed.

## Trying to beat kNN (`benchmark_voting.py`)

Same MNIST setup (50,000 training images, blur+cosine+PCA30 distance for every
method, settings chosen on validation, official test set scored once per row).

| method | test accuracy | memory |
|---|---|---|
| kNN storing all 50,000 images | **0.976** | 50,000 images |
| colony, strongest cell decides | 0.972 | 50,000 cells |
| kNN storing 20,000 images | **0.971** | 20,000 images |
| colony, strongest cell decides | 0.968 | 20,000 cells |
| colony, all cells vote (old rule) | 0.944 | 20,000 cells |

**Result: the colony did not beat kNN.** It came close (0.972 vs 0.976), and the
gaps of 0.3 to 0.4 points are about the size of the noise on a single run.

What was tried:
- **Per-cell learned distance** (`Colony(adaptive=True)`): each cell learns which
  dimensions to trust (enemy spread divided by own-class spread). Validation
  accuracy 0.965 vs 0.972 without it, and 4x slower. No gain, so it is off by
  default and not used above.
- **Decision rule** (`Colony(vote_k=1)`): the original rule let every nearby cell
  vote, so crowds of cells drowned out the closest one. Letting only the
  strongest cell decide raised accuracy from 0.944 to 0.968 (20,000 cells). This
  was the real bottleneck, and the largest improvement in this project.
- More cells always helped (12k: 0.967, 20k: 0.969, 30k: 0.974, 50k: 0.978 on
  validation), up to the point where the colony stores about as many cells as
  kNN stores images. At that point it is essentially kNN with refined territories.

**Honest conclusion.** On MNIST, the colony's cells are a compressed version of
kNN's memory, and they cannot beat the thing they approximate when the metric is
the same. To beat kNN the colony would need information kNN does not use: a better
learned metric (the per-cell version did not deliver one) or a different kind of
cell, for example one that covers a curved region of digit variations.
