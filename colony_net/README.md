# Colony network

A classifier built from living **cells** instead of layers. No weight matrices,
no backpropagation, no gradients.

Each cell has a center, a radius, a class and an energy. Cells are born where the
colony is wrong, drift toward their own class, shrink away from other classes,
split when busy and die when useless. To classify, the strongest cell decides.
Details are in the docstring of `colony.py`.

## Files

| file | what it is |
|---|---|
| `colony.py` | the colony (birth, contact, mitosis, death, decision rule) |
| `layered.py` | two stacked colonies: a sensor colony that learns local patterns, region pooling, feature selection, then a decision colony |
| `sensors.py` | loader for real sensor time series (UCR/UEA archive): smartwatch, hand motion, appliance current/power |
| `fast.py` | `FastColony`: groups cells into regions so a query is routed to a few regions and compares with only the cells inside |
| `subspace.py` | cells that cover a small flat patch (a center plus learned directions of variation) instead of a point |
| `metrics.py` | distance measures as input transforms: blur, cosine, PCA |
| `baselines.py` | kNN and a normal backprop network, for honest comparison |
| `datasets.py`, `sequences.py`, `mnist.py` | toy 2-D data, motif sequences, MNIST download/loader |
| `benchmark.py`, `benchmark_mnist.py`, `benchmark_subspace.py`, `benchmark_fast.py`, `benchmark_training.py`, `benchmark_sensors.py`, `benchmark_continual.py` | the benchmarks |
| `test_*.py` | 24 tests |

Setup: `pip install -r requirements.txt`. Run `python3 benchmark.py`,
`python3 benchmark_mnist.py --train 10000`, `python3 -m pytest -q`.
The `evolving_agents/` folder at the top of the repo is a separate small project.

## What the experiments showed

Everything below is one run, one split, one seed.

**Toy 2-D problems** (spirals, checkerboard): the colony ties kNN and a backprop
network (0.77 to 0.99 accuracy depending on noise).

**Learning a new class later:** after learning two spiral arms, then training only
on a third, the colony keeps 0.944 on the first two. A backprop network falls from
1.000 to 0.071 (catastrophic forgetting).

**Layers help only when the data matches them.** On sequences where a motif can
appear anywhere, the layered colony scores 1.000 and flat methods 0.41 to 0.57
(the same idea as a convolutional network). On 8x8 digits, pooling over the whole
image failed because position matters; pooling inside regions fixed it (0.913 to
0.954).

**MNIST** (50,000 training images, test set scored once):

| method | test accuracy | memory |
|---|---|---|
| backprop MLP | 0.978 | 118k weights |
| kNN, all images | 0.976 | 50,000 images |
| colony | 0.972 | 50,000 cells |
| kNN, 20,000 images | 0.971 | 20,000 images |
| colony | 0.968 | 20,000 cells |

What moved the colony from 0.86 to 0.97:
- **Decision rule** was the biggest gain: letting only the strongest cell decide
  instead of every nearby cell (0.944 to 0.968 at 20,000 cells).
- **Distance measure**: blur + cosine + PCA30 instead of raw pixels (0.860 to 0.895
  at 8,000 cells) and 5x faster training because vectors shrink from 784 to 30.
- **Number of cells**: more always helped, up to roughly one cell per training image.

What did not work: a per-cell learned distance (no gain, 4x slower).

## Subspace cells (`subspace.py`, `benchmark_subspace.py`)

Idea: a point cell needs hundreds of copies to cover all the ways a digit can
slant or thicken. A subspace cell learns a few directions of variation around its
center and measures distance to that flat patch, so one cell covers a whole family.

**Where it worked:** 2-D spirals. Each cell becomes a short line segment tracing
the arm: 41 cells instead of 265, same accuracy (1.000).

**Where it did not pay off: MNIST.** Subspace cells are better *per cell*, but each
stores 9x more numbers (center plus 8 directions), so the fair comparison is equal
memory. Test accuracy, blur+cosine+PCA30 distance:

| training images | memory (numbers stored) | point colony | subspace colony | kNN |
|---|---|---|---|---|
| 10,000 | 135,000 | **0.961** (4,500 cells) | 0.953 (500 cells) | 0.966 (300,000) |
| 10,000 | 270,000 | 0.956 (9,000 cells) | **0.959** (1,000 cells) | |
| 50,000 | 405,000 | **0.964** (13,500 cells) | 0.958 (1,500 cells) | 0.976 (1,500,000) |
| 50,000 | 1,080,000 | **0.972** (36,000 cells) | 0.965 (4,000 cells) | |

At equal memory the point colony is as good or better, and it is much faster to
train and query. Things that did not help: a "sleep" step that rebuilds cells
from the samples they own (worse), evicting weak cells when the cap is full
(much worse), and choosing directions that avoid enemy classes (no gain). They
were removed.

**Takeaway.** Cells that capture local structure shine when the data really lies
along low-dimensional curves (spirals). On MNIST in a 30-number feature space,
storing more simple cells beats storing fewer complicated ones.

## Fast colony (`fast.py`, `benchmark_fast.py`)

A trained colony answers a query by comparing it with *every* cell, though almost
all are nowhere near it. `FastColony` groups the cells into about sqrt(n) regions
(k-means over the cell centers). A query is routed to its `probe` closest regions
and compared only with the cells inside, then the strongest cell decides.

MNIST, 20,000-cell colony, full 10,000-image test set, one query at a time on one CPU:

| method | test accuracy | same answer as exhaustive | ms / query | speedup |
|---|---|---|---|---|
| exhaustive (every cell) | 0.9679 | - | 0.830 | 1x |
| fast, probe 1 | 0.9432 | 95.1% | 0.024 | 35x |
| fast, probe 3 | 0.9648 | 98.4% | 0.029 | 29x |
| **fast, probe 5** | **0.9674** | 99.1% | 0.038 | **22x** |
| fast, probe 8 | 0.9686 | 99.6% | 0.051 | 16x |

So probing 5 of 141 regions keeps accuracy within 0.05 points of the exhaustive
answer while being 22x faster. Probing too few regions (1) loses 2.5 points.

Caveats: speed is measured in plain numpy on one machine, and the speedup is
for one-at-a-time queries; the exhaustive version uses fast matrix code when
queries arrive in big batches (about 1.5x faster than one at a time here, so
the gap is smaller there). Storing the centers as 8-bit integers was also tried; it
saved memory but was slower in numpy, so it was removed. A first version of this
file had a bug (it ignored the query's own length, which matters because every
cell's distance is divided by its own radius); the benchmark caught it as
accuracy that got worse when more regions were probed.

## Faster training (`Colony(route=True)`, `benchmark_training.py`)

The same routing idea speeds up learning. A region index over the cells (rebuilt
as the colony grows) lets each training sample be compared only with cells in its
closest `probe` regions plus the cells born since the last rebuild, instead of
with every cell. Same 20,000-cell colony, 50,000 MNIST training images, 3 epochs:

| training | val acc | test acc | time | speedup |
|---|---|---|---|---|
| exhaustive | 0.9685 | 0.9679 | 111 s | 1x |
| routed, probe 5 | 0.9735 | 0.9659 | 34 s | 3.2x |
| routed, probe 3 | 0.9715 | 0.9681 | 28 s | 4.0x |

Accuracy is unchanged within run-to-run noise (differences of 0.2 points either way).
Caveats: the approximation can miss a far-away enemy cell when sizing a newborn
cell's territory; wall-clock time depends on the machine (an earlier exhaustive run
took 70 s); the remaining time is mostly Python overhead per sample, so a compiled
or batched implementation could go further.

Together with `FastColony` for queries, both training and answering now avoid
looking at cells that are nowhere near the sample.

## Real sensor streams (`sensors.py`, `benchmark_sensors.py`)

Five real datasets from the public UCR/UEA time-series archive: smartwatch
accelerometer+gyroscope (BasicMotions, 80 series), hand motion (GunPoint, 200),
appliance current (PLAID, 1,074), appliance power (ACSF1, 200) and electricity
demand (ItalyPowerDemand, 1,096). Each series is resampled to 64 points per channel
and standardised. Every number is the mean over 10 random orderings (± std).
The colony uses one setting everywhere, with radii taken from the first 30 arrivals.

**1. Streaming, test-then-train** (each sample is predicted before it is learned;
accuracy over the whole stream):

| dataset | colony | kNN | online neural net |
|---|---|---|---|
| BasicMotions | 0.501 | **0.680** | 0.481 |
| GunPoint | 0.849 | **0.892** | 0.658 |
| PLAID | **0.508** | 0.465 | 0.389 |
| ACSF1 | **0.504** | 0.488 | 0.150 |
| ItalyPowerDemand | **0.962** | 0.961 | 0.935 |

The colony learns in one pass, never revisits a sample, and beats the online
neural network everywhere. It is level with kNN, ahead on three datasets and
behind on two (the two with the fewest samples or most dimensions).

**2. New classes later.** Learn half the classes, then only the other half. Accuracy
on the first half's classes, compared with the same model trained on everything
together (the gap is what was forgotten):

| dataset | colony: later vs together | online net: later vs together | kNN |
|---|---|---|---|
| BasicMotions | 0.639 vs 0.768 | 0.443 vs 0.563 | 0.787 |
| GunPoint | 0.351 vs 0.935 | 0.000 vs 0.898 | 0.957 |
| PLAID | 0.446 vs 0.565 | 0.016 vs 0.339 | 0.516 |
| ACSF1 | 0.343 vs 0.477 | 0.010 vs 0.168 | 0.611 |
| ItalyPowerDemand | 0.655 vs 0.974 | 0.006 vs 0.965 | 0.964 |

**The colony forgets less than the online network, but it does forget.** It loses
about 12-13 points on the four-to-eleven-class sets and a lot on the two-class sets,
where new-class samples fall inside the old cells' territory and shrink them. The
online network loses nearly everything. kNN cannot forget because it keeps every
sample. This is weaker than the spiral demo earlier in this README, where the classes
were well separated. Switching off cell death did not help; punishing only the single
strongest wrong cell helped on ACSF1 (0.343 to 0.505) but not elsewhere, so it was
not adopted.

**3. Spotting never-seen classes** (AUROC, 0.5 = chance, 1.0 = perfect):

| dataset | colony | kNN |
|---|---|---|
| BasicMotions | 0.792 | **0.857** |
| GunPoint | 0.609 | **0.885** |
| PLAID | **0.629** | 0.620 |
| ACSF1 | **0.622** | 0.590 |
| ItalyPowerDemand | 0.763 | **0.879** |

The colony's "no cell fires strongly" signal is a usable novelty detector but not a
better one than plain distance to the nearest stored sample.

**Verdict for sensor data.** Single-pass streaming learning works and is competitive
with kNN. Memory: kNN keeps every sample, while the colony ended with cells equal to
17% (ItalyPowerDemand), 31% (GunPoint), 71% (ACSF1), 83% (PLAID) and 92%
(BasicMotions) of the sample count, so the saving is real on only two of five datasets.
The claimed advantage in learning new classes without forgetting
holds only partly on real data, and the novelty signal is no better than kNN's.
All datasets are small (80 to 1,096 series), so differences of a few points are
within noise.

## Reducing forgetting (`benchmark_continual.py`)

The sensor tests showed the colony forgets old classes when new ones arrive. Four
subagents each tried a different fix in an isolated copy of the code; I rebuilt the
useful parts and added one more idea of my own. Everything below is measured on 10
random seeds (200-209) that no option was tuned on. Four options, all off by default:

- `protect=True`: a cell that has ever fired on its own class cannot die.
- `decision_power=0.5` (with `vote_k=1`): rank cells by distance / radius^0.5 instead of
  distance / radius, so large new cells stop beating small old ones.
- `geometric_shrink=0.5`: an enemy hit sets radius <= 0.5 x distance to the enemy
  sample, so repeated hits do not keep shrinking a cell; energy is charged only when
  the radius actually retreated.
- **Rehearsal**, `fit(..., rehearse=1.0, rehearse_scale=2.0)`: while learning new classes the
  colony "dreams": each epoch it draws pretend samples from its existing cells (a
  center plus noise about `rehearse_scale` radii wide, labelled with that cell's class)
  and mixes them into training, so old territory stays contested. No old data is kept.

Average over the five sensor datasets (higher is better everywhere):

| options | old classes after new ones | same model trained together | streaming |
|---|---|---|---|
| none (baseline) | 0.401 | 0.721 | 0.669 |
| protect | 0.436 | 0.737 | 0.669 |
| protect + power | 0.505 | **0.749** | 0.696 |
| protect + power + rehearsal | 0.524 | 0.749 | 0.696 |
| protect + power + geometric | 0.550 | 0.725 | **0.707** |
| protect + power + geometric + rehearsal | **0.619** | 0.725 | 0.707 |
| kNN (keeps every sample, cannot forget) | 0.744 | 0.744 | 0.702 |

(Rehearsal only acts when classes arrive in sequence, so its 'together' and streaming
columns equal the row above.) Per dataset, old classes after new ones:

| options | BasicMotions | GunPoint | PLAID | ACSF1 | ItalyPowerDemand |
|---|---|---|---|---|---|
| baseline | 0.520 | 0.153 | 0.452 | 0.366 | 0.512 |
| everything incl. rehearsal | **0.711** | 0.464 | **0.587** | **0.584** | 0.748 |
| kNN | 0.712 | 0.953 | 0.532 | 0.566 | 0.958 |

**Reading it.**
- Old-class accuracy went from 0.401 to 0.619 (+22 points) and it rose on all five
  datasets. On the three multi-class sets (BasicMotions, PLAID, ACSF1) the colony now
  matches or slightly beats kNN, which keeps every sample; on the two-class sets
  (GunPoint, ItalyPowerDemand) a large gap to kNN remains (0.46 vs 0.95 and 0.75 vs
  0.96). With only two classes, the old class is gone and the boundary to the new
  class cannot be recovered from pretend samples alone.
- On streaming, the colony with these options (0.696-0.707) is level with kNN (0.702).
- Test sets are small (80 to 1,096 series), so single-dataset differences of a few
  points are noise; the averages and the consistent direction are what to trust.

**Cost on ordinary batch problems** (10,000 MNIST images; 5 toy seeds):

| option set | MNIST test | noisy toy problems |
|---|---|---|
| none | 0.962 | baseline |
| protect + power | 0.964 | about -1 point |
| protect + power + geometric | 0.948 | about -1.5 to -2 points |

The geometric rule alone causes the MNIST drop (0.940 on its own). So there are two modes:
- **Streaming / new classes later (sensor-like data):**
  `Colony(vote_k=1, protect=True, decision_power=0.5)` and `fit(..., rehearse=1.0, rehearse_scale=2.0)`
  for the later phases; add `geometric_shrink=0.5` when retention matters most and a
  ~1.5 point loss on big batch problems (and 2.4 points on 'together' here) is acceptable.
- **One-off batch training on a large fixed dataset:** leave everything off.

**Spacing cap and interpolation rehearsal (fresh seeds 500-509, never tuned on).** Two more
options, off by default. `spacing=0.5` caps a newborn cell's radius at half the median
nearest-neighbour distance between samples of its own class, which stops big cells from
swallowing a class that has only a few samples. `fit(..., rehearse_mix=0.7)` makes most pretend
samples lie between a cell and a neighbouring cell of the same class. Old classes after new ones:

| options | BasicMotions | GunPoint | PLAID | ACSF1 | ItalyPowerDemand | average |
|---|---|---|---|---|---|---|
| baseline | 0.676 | 0.286 | 0.409 | 0.314 | 0.409 | 0.419 |
| protect + power | 0.735 | 0.310 | 0.482 | 0.564 | 0.548 | 0.528 |
| + geometric + rehearsal | 0.829 | 0.529 | 0.547 | 0.579 | 0.737 | 0.644 |
| + spacing, measured from a ring of 40 recent raw samples per class | 0.813 | 0.904 | 0.549 | 0.548 | 0.958 | 0.754 |
| + same, + interpolation rehearsal | 0.871 | 0.915 | 0.572 | 0.548 | 0.959 | **0.773** |
| + spacing measured from cells only (no raw samples) | 0.805 | 0.497 | 0.567 | 0.552 | 0.624 | 0.609 |
| + cells-only spacing + interpolation | 0.844 | 0.533 | 0.583 | 0.554 | 0.803 | 0.663 |
| kNN (keeps every sample) | 0.844 | 0.934 | 0.525 | 0.588 | 0.967 | 0.772 |

- With spacing from the sample ring, the two-class gap to kNN closes (GunPoint 0.92, Italy 0.96)
  and the average (0.773) matches kNN (0.772). The catch: this keeps 40 raw samples per class,
  so it is no longer free of stored data. Measuring spacing from the cells alone does not give
  that gain (0.663).
- On 'together' and streaming the new options change little (0.753 and 0.708 averages, kNN
  0.772 and 0.704). On 10,000 MNIST images the spacing cap costs nothing (test 0.962 without, 0.964 with either spacing source, 0.965 with protect + power + spacing); I have not re-run the toy problems.

**Class-incremental MNIST** (`benchmark_incremental_mnist.py`, `benchmark_incremental_fix.py`,
`benchmark_incremental_learned.py`; five tasks of two digits, 2,500 training images per task, single head over all
seen classes, official test set, 3 seeds). My first attempt (hand-built features, rehearsal) was weak: average
0.83, final 0.57. Two causes were found and fixed:

1. **A new class flooded the colony with thousands of tiny cells** that ate old territory. The new option
   `fit(..., max_new_cells=b)` caps the cells a task may add; `Colony(decision_power=0)` (nearest centre wins)
   and optional `exemplars=m` (m real samples per class kept and replayed) go with it.
2. **Learned patch features** (dictionary + PCA fitted on the first task only, then frozen) separate the classes far
   better, together with the spacing cap.

Test accuracy on all seen classes; average over the five tasks, final (after task 5), memory:

| method | average | final | memory |
|---|---|---|---|
| MLP, fine-tuned only | 0.443 | 0.190 | n/a |
| MLP + replay of 200 stored images | 0.906 | 0.785 | 200 images |
| kNN on blur+PCA30, all images | 0.985 | 0.965 | 12,500 images |
| colony, old setup (hand-built features, rehearsal) | 0.826 | 0.567 | |
| colony, hand-built features, cap 350 cells per task, 20 stored images per class | 0.961 | 0.918 | 1,750 cells + 200 images |
| colony, learned features + spacing | 0.981 | 0.957 | 9,700 cells + 400 raw samples |
| colony, learned features + spacing + cap 700 cells per task | 0.979 | 0.952 | 3,500 cells + 400 raw samples |

The first two colony rows and the kNN row are the subagents' 3-seed numbers (first row of the cap also re-run
by me on seeds 10-12: 0.961 and 0.918). The two learned-feature rows are from my re-run on seeds 10-12, which nothing was
tuned on: learned + spacing 0.980 / 0.955 (8,774 cells); with a cap of 350 per task 0.974 / 0.943 (1,750 cells);
with cap 700 0.979 / 0.952 (3,500 cells). The cap in the table is the one setting I chose on a held-out check; I did not tune it separately
for each seed.

What this means. The colony now keeps old classes well when digits arrive in pairs: first-task digits are
still recognised at about 0.98 at the end. It beats the replay MLP by a wide margin and is within 1-2 points of kNN. The
memory claim needs care: a cell holds 51 numbers (centre plus radius), so 3,500 cells is about 180k numbers against
375k for kNN's 12,500 stored images, a bit under half; the 9,700-cell version stores more numbers than kNN.
Rehearsal from pretend samples adds almost nothing once the cap and spacing are in place. Caveats: the colony rows
use 1 epoch per task (2 epochs caused the cell count to explode without a cap); the per-task cap assumes tasks of
similar size; the dictionary was learned on digits 0 and 1 only and MNIST patches are generic, so a different data
domain may need a re-fit; and one benchmark (MNIST in pairs) does not make a general claim.

What the subagents found that did not work: a radius floor from own-class evidence (no
useful gain) and support-weighted consolidation (it helped sensor data but cost 1 point
on MNIST at the setting tried, and its threshold depends on data scale). Rehearsal
settings were tuned on seeds 100-109 and then confirmed on 200-209 above.

## Learned features (`learned_patches.py`, `benchmark_learned_patches.py`)

The colony's MNIST accuracy used to rest on a hand-built distance (blur + cosine + PCA).
Three subagents tried to replace it with learned features, with no backprop. Everything was
tuned on a validation split (images 50,000-52,000) and scored on the official test set; training
set of 10,000 images, `Colony(max_cells=5000, vote_k=1)`.

| features | dimension | test |
|---|---|---|
| raw pixels + cosine + PCA30 (nothing learned or hand-tuned except PCA) | 30 | 0.961 |
| hand-built blur + cosine + PCA30 | 30 | 0.962 |
| colony-driven linear metric (pull toward own cell, push from enemy cell) | 30 | 0.963 (tie) |
| LDA, per-class subspaces, Fisher pixel weights | 9-80 | 0.898-0.953 (worse) |
| two-level hierarchy of patch cells (partial run, validation only) | 150 | at most 0.917 (worse) |
| **learned patch detectors + PCA50** | 50 | **0.973** |

**Learned patch detectors.** 150,000 random 6x6 patches are normalised and whitened (statistics only).
Colony-style growth makes 100 detectors (a patch nobody matches is born as a new detector, otherwise the
winner drifts toward it), then 15 rounds of k-means refine them. An image is encoded as every
detector's response at every position, max-pooled over a 3x3 grid, then cosine + PCA50.
The dictionary takes about 7 s to learn.

I re-ran the final setting myself on two other random training subsets (no retuning, same
radii as the subagent's validation choice): learned patches 0.974 and 0.973 against hand-built
0.963 and 0.964, so the gain is about 1 point and not noise on one split. The subagent's own
run gave 0.973 against 0.962.

Caveats: the gain is about 1 point, one dataset (MNIST at 10,000 training images), and
not yet tried with more training data or on the sensor datasets. The detectors are learned by
competitive learning and k-means, not by the colony's own energy rules; the 'growth'
step is the only colony-style part. The hierarchy and colony-driven-metric code was
not kept: the first did not beat the baseline and the second only tied it.

**At 50,000 MNIST training images** (20,000 cells, my own run, test set scored once per setting):
learned patches give 0.975 at two different radius settings, against 0.968-0.972 for the
hand-built features, so the gain shrinks from about 1 point (10,000 images) to about 0.4-0.7 points.
kNN on the same learned features reaches 0.984, so the colony stays below kNN here.

**On the sensor datasets** (`learned_patches_1d.py`, `benchmark_learned_sensors.py`): a 1-D version
(windows of 8-16 time steps, all channels together, same growth + k-means dictionary, max-pooled over 1-4 time
regions). Hyperparameters are chosen on a validation part carved from the training split only; 10 seeds
(600-609), random 70/30 splits, mean accuracy. Numbers from a subagent and re-run by me with identical results.

| all classes trained together | BasicMotions | GunPoint | PLAID | ACSF1 | ItalyPower | average |
|---|---|---|---|---|---|---|
| kNN on raw series | 0.800 | 0.940 | 0.510 | 0.605 | 0.960 | 0.763 |
| colony, raw series | 0.779 | 0.887 | 0.540 | 0.468 | 0.962 | 0.727 |
| colony, learned 1-D patches | 0.946 | 0.967 | 0.700 | 0.460 | 0.950 | **0.804** |
| colony protect + power, raw | 0.775 | 0.917 | 0.564 | 0.625 | 0.964 | 0.769 |
| colony protect + power, learned | 0.950 | 0.977 | 0.709 | 0.580 | 0.953 | **0.834** |

- Big gains on BasicMotions, PLAID and GunPoint (series with motifs at varying times). No gain on
  ACSF1 (kNN is best there) and none on ItalyPowerDemand (already at its ceiling).
- **Old classes after new ones got worse on average** (protect + power colony): learned 0.528 against
  raw 0.568 (kNN 0.769). It wins on BasicMotions (0.91 against 0.71) and PLAID (0.65 against 0.54) but loses badly on the
  two-class sets (GunPoint 0.32 against 0.51, ItalyPower 0.28 against 0.50). Spacing, rehearsal and geometric shrink
  have not been tried with learned features, so the forgetting fixes above do not yet apply to them.
- Some chosen configurations append coarse per-channel means (`raw=8`), because patch normalisation drops absolute level.
  BasicMotions mostly chose `raw=0` and still gained, but I did not run an ablation without it for the other sets.
- The 24 configurations tried per dataset are a random subset of 504, and validation sets are small (17 series on BasicMotions), so selection is noisy.

**Forgetting fixes on learned features** (`benchmark_learned_continual.py`). With only protect + power, learned
1-D features forget more than raw ones (0.52 against 0.58). The fixes from the section above carry over
and close the gap; the learned dictionary was fitted on the first-half classes only and then frozen.
Settings (chosen on seeds 700-704, confirmed on 800-809 by a subagent, then re-run by me on seeds 1000-1009
that nothing was tuned on): learned patches k=8, K=64, grid 2, alpha 0.5 plus 8 coarse per-channel means,
`Colony(vote_k=1, protect=True, decision_power=0.5, spacing=0.5)`, `fit(..., rehearse=2.0, rehearse_scale=2.0, rehearse_mix=0.7)`.

Seeds 1000-1009, average over the five datasets (old classes after new ones | same model trained together):

| features and options | later | together |
|---|---|---|
| kNN on raw series | 0.749 | 0.749 |
| raw, protect + power | 0.512 | 0.744 |
| raw, all fixes | 0.784 | 0.767 |
| learned, protect + power | 0.571 | 0.831 |
| learned, + spacing | 0.757 | 0.835 |
| **learned, all fixes** | **0.822** | **0.835** |

Per dataset (later), learned with all fixes: BasicMotions 0.946, GunPoint 0.958, PLAID 0.709, ACSF1 0.593,
ItalyPowerDemand 0.906. On the earlier seeds 800-809 the learned and raw 'later' scores were a tie (0.788 against 0.793); on
these fresh seeds learned is ahead by about 4 points, so call it a tie to a small gain, with learned clearly ahead
in 'together' (about 7 points). Geometric shrink hurt learned features, and spacing from cells only (no raw samples
kept) was unreliable, so the recipe keeps the small ring of raw samples. Growing the dictionary when new classes
arrive did not help: the new classes' short patches are matched about as well by the old dictionary, so growth only
adds detectors for rare patches and their noise outweighs the benefit (average 0.54 against 0.57 frozen).

**Colony-native feature learning** (`colony_patches.py`, `benchmark_colony_patches.py`). The dictionary above used
k-means rounds after the colony-style births. `ColonyPatches` removes k-means: patches stream past once, a
patch nobody matches is born as a detector (energy 2), the winner drifts toward it and gains energy, every
detector slowly loses energy so idle ones die, high-energy detectors with spread-out wins split, and the top
runners-up lose a little energy. No labels and no batch refinement. On MNIST at 10,000 images (K=100, same
encoding and colony as above) a subagent measured test 0.9739 (mean of 3 dictionary seeds) against 0.9729 for growth
+ k-means; I re-ran it on two other training subsets: 0.9723 and 0.9741 against 0.973 and 0.9741. So it is a tie,
and the feature learner now follows the colony's own rules. Honest details:
- Births plus drift alone (no energy, death or splitting) are just as good, so the colony-style extras here
  do not add accuracy; they cost nothing either. It takes about 17 s instead of 2 s.
- Using the image labels did not help: a detector whose energy depended on how class-pure its firing was
  could be pruned to about 70 detectors at the same accuracy, but accuracy did not rise; splitting hurt; class-conditional
  drift gave no gain. The class information sits in the combination of detectors, not in single ones. That code
  was not kept.

**Cell cap on the sensor datasets** (`benchmark_sensors_budget.py`). The per-phase cap that fixed class-incremental
MNIST also helps here, with the cap given as a fraction of the phase's training series (these sets are tiny).
Tuned on seeds 700-704 by a subagent, confirmed by the subagent on 1100-1109 and by me on seeds 1200-1209 (10 seeds,
nothing tuned on them). Average old-class accuracy after new ones | all classes together | cells after learning the new classes:

| features and recipe | later | together | cells |
|---|---|---|---|
| kNN on raw series | 0.768 | 0.768 | n/a |
| raw, previous best recipe | 0.805 | 0.792 | 773 |
| raw, cap | 0.801 (cap 0.6) - 0.821 (cap 1.0) | 0.745 - 0.792 | 222 - 337 |
| learned, previous best recipe | 0.812 | 0.842 | 823 |
| **learned, cap 1.0 + 2 stored examples per class + spacing + rehearsal** | **0.834** | **0.842** | **347** |
| learned, cap 0.6 + nearest-centre + 5 stored examples per class + spacing + rehearsal | 0.835 | 0.833 | 222 |
| same without rehearsal | 0.810 | 0.833 | 222 |

Takeaways: with learned features the cap gives the same or slightly better old-class accuracy than the previous
recipe with 2.4-3.7 times fewer cells (the 1.0 cap also keeps the 'together' score; the tighter 0.6 cap loses
a point there). Rehearsal is still needed (dropping it costs 2.5 points). Caps of 0.1-0.2 collapse accuracy, a cap without spacing is bad on tiny
data, and raw features gain accuracy only at the loose cap. The subagent's first confirmation (seeds 1100-1109) gave
0.844 for the 0.6 cap against 0.803 for the previous recipe; on mine the gap is 0.835 against 0.812, so the gain is
2-4 points and differences below 2 points are noise. A per-phase cell count of 33-84 on these sets is a coarse prototype count.

## Honest conclusion

The colony is not a standard neural network, and not a better one. It is closest to
a self-organising, compressed nearest-neighbour memory. It matches kNN at equal
memory but does not beat it, and it learns no features of its own except in the
layered version on suitable data. Its real strengths are training without
backpropagation, learning new classes without forgetting, and decisions you can
inspect (each answer points to one cell).
