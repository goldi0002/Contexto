# Colony network

A small learning system with no layers and no backpropagation. It is a population of **cells**; each has a
centre, a radius, a class and an energy. A sample makes nearby cells fire (`exp(-d²/2R²)`), and the strongest cell
decides the class (`vote_k=1`).

Learning is local:

- **Birth.** A sample the colony gets wrong (or barely covers) becomes a new cell.
- **Contact.** A cell that fires on its own class gains energy and drifts toward the sample. One that fires on another class loses energy and shrinks.
- **Mitosis.** A cell with high energy splits.
- **Death.** A cell with low energy that is in play dies.

In practice it behaves like a compressed, self-organising nearest-neighbour memory, and every decision can be traced to
one cell. It does not beat kNN. What it offers: no backprop, fast updates, new classes learned later with little
forgetting, and fewer stored items than kNN.

## Files

| file | what |
|---|---|
| `classifier.py` | **`ColonyClassifier`**: the easy-to-use interface (below) |
| `colony.py` | the colony and its opt-in options (below) |
| `fast.py` | `FastColony`: k-means regions, about 22x faster queries, same accuracy |
| `learned_patches.py` | learned image features: patch detectors (births + k-means), max-pooled |
| `learned_patches_1d.py` | the same for time series |
| `metrics.py`, `datasets.py`, `mnist.py`, `sensors.py`, `baselines.py` | distances and PCA, toy data, MNIST loader, sensor loader (downloads UCR/UEA sets), kNN and small MLP baselines |
| `benchmark*.py` | one script per table below |
| `test_*.py` | 19 tests (`python3 -m pytest -q`) |

Run from `colony_net/`: `python3 benchmark_mnist.py --train 10000`, `python3 benchmark_sensors.py`, and so on.

## Using it: `ColonyClassifier`

```python
from classifier import ColonyClassifier

clf = ColonyClassifier(max_cells=5000, budget=700, normalize=True)   # budget = max new cells per call
clf.partial_fit(X_first, y_first)      # learn some classes
clf.partial_fit(X_later, y_later)      # later: new classes may appear; old ones are kept
clf.predict(X)                         # labels can be any hashable values
clf.explain(x)                         # which cell decided: label, distance, radius, energy
clf.memory()                           # cells, numbers stored in cells, raw samples kept
clf.save("model.npz"); clf = ColonyClassifier.load("model.npz")   # a loaded model can keep learning
```

It takes plain feature vectors (rows of numbers) on one consistent scale; radii are set automatically from
the spread of the first samples, and the defaults are the recipe measured below (strongest cell decides, protected cells,
spacing cap). Check on MNIST with the learned patch features, with no tuning of the radii (10,000 training images): one
batch fit scores 0.976; learning the five digit pairs one after another with `budget=700` gives 0.965 on all ten digits
at the end with 3,421 cells (0.999, 0.991, 0.980, 0.979 after the first four pairs). One run, one seed.

## Options in `colony.py` (all off by default)

| option | what it does |
|---|---|
| `vote_k=1` | the strongest cell decides (the biggest accuracy gain over letting all cells vote) |
| `route=True` | fast training: only nearby cells are examined (3-4x faster, same accuracy) |
| `protect`, `decision_power=0.5` | a cell that ever fired on its class cannot die; large cells win less often |
| `geometric_shrink=0.5` | an enemy hit sets radius <= 0.5 x distance to the enemy |
| `spacing=0.5` | caps a new cell's radius at half the class's own sample spacing (keeps a ring of 40 recent real samples per class) |
| `fit(..., rehearse=, rehearse_scale=, rehearse_mix=)` | "dreaming": pretend samples drawn from existing cells, optionally between neighbouring cells |
| `fit(..., max_new_cells=b)` | at most b cells added per fit, so a new class cannot flood the colony |
| `exemplars=m` | keep m real samples per class and replay them in later fits |

## What was measured

Everything below is test accuracy. Numbers marked "re-run" were re-checked by the author on random subsets or
seeds that nothing was tuned on.

### Images (MNIST)

| 10,000 training images | test |
|---|---|
| colony on blur + cosine + PCA30 (hand-built) | 0.962 |
| colony on cosine + PCA30 of raw pixels | 0.961 |
| **colony on learned patch features** | **0.973** (re-run on two other subsets: 0.974, 0.973) |

Learned patch features: 100 patch detectors are grown from 6x6 patches (a patch no detector matches becomes a new
detector, otherwise the winner drifts toward it, then k-means rounds), each image is encoded as every detector's
max response over a 3x3 grid, then cosine + PCA50. The dictionary takes about 7 s to learn.
With 50,000 images the colony reaches 0.975 (hand-built features: 0.968-0.972), and kNN on the same learned
features reaches 0.984, so the colony stays below kNN.

Two more accuracy ideas were tried on MNIST by subagents (not re-run by me, code not kept):
- **Several patch sizes together** (4x4 + 6x6 + 10x10): 0.9768 against 0.9741 for 6x6 alone at 10,000 images (mean of 3 subsets), 0.9764 against 0.9742 at 50,000. Most of that comes from using one larger patch, not from combining sizes. Within noise.
- **Shifted copies of the digits:** no gain (the features are already shift-tolerant) and 4x more cells. **Testing on 9 shifted copies and averaging** gives about +0.3 to +0.4 points (0.9759 against 0.9721 at 10,000 images, 0.9757 against 0.9725 at 50,000), but makes each query 9x slower, which works against the speed goal.
- Neither closes the gap to kNN on the same features (0.984 at 50,000 images; the colony stays near 0.976).

### Sensors / time series (five small UCR/UEA datasets)

Learned 1-D patch features (windows of 8-16 steps, all channels, max-pooled) lift the all-classes-together
average from 0.727 to 0.804 (kNN 0.763), with large gains on BasicMotions, PLAID and GunPoint and none on ACSF1.

Classes arriving later: learn half the classes, then only the other half; accuracy on the first half, averaged over
the five datasets (seeds 1200-1209, re-run):

| recipe | old-class accuracy after new classes | cells |
|---|---|---|
| plain colony (earlier measurement) | 0.419 | |
| kNN on raw series | 0.768 | |
| learned features + protect + power + spacing + rehearsal | 0.812 | 823 |
| **same + per-phase cell cap 1.0, 2 stored examples per class** | **0.834** | **347** |

The all-classes-together score is also 0.842 for the capped recipe. Differences below about 2 points are noise
(sets have 80 to 1,100 series). Rehearsal is still needed; caps of 0.1-0.2 of a phase collapse accuracy.

### Class-incremental MNIST (five tasks of two digits, single head over all seen classes)

| method | average over tasks | after the last task | memory |
|---|---|---|---|
| MLP, fine-tuned only | 0.443 | 0.190 | |
| MLP + replay of 200 stored images | 0.906 | 0.785 | 200 images |
| kNN, all seen images | 0.985 | 0.965 | 12,500 images |
| colony, old setup (hand-built features, rehearsal) | 0.826 | 0.567 | |
| colony, learned features + spacing | 0.980 | 0.955 | 8,774 cells + 400 raw samples (re-run) |
| + cap of 700 new cells per task | 0.979 | 0.952 | 3,500 cells + 400 raw samples (re-run) |

Two causes were fixed: a new class used to flood the colony with thousands of tiny cells (the cap), and the
hand-built features separated the classes poorly (learned features, frozen after the first task). A cell holds 51
numbers, so 3,500 cells is about 180,000 numbers against 375,000 for kNN's 12,500 stored images. The 8,774-cell
version stores more numbers than kNN.

### Text embeddings from a pretrained model (Banking77)

`benchmark_embeddings.py`: 77 bank-customer intents arrive in 7 groups of 11 (random order per seed, 3 seeds); each sentence is a
300-number vector from pretrained spaCy `en_core_web_md` word vectors (averaged over the sentence). The model learns each group
only from that group's sentences and is scored on the official test sentences of all intents seen so far, single head.
Test accuracy after groups 1..7:

| method | after group 1 | after group 4 | after group 7 | average over groups | stored |
|---|---|---|---|---|---|
| MLP, fine-tuned only | 0.798 | 0.186 | 0.121 | 0.286 | |
| MLP + replay of 200 sentences | 0.846 | 0.349 | 0.237 | 0.409 | 200 sentences |
| kNN, all sentences | 0.786 | 0.558 | 0.471 | 0.588 | 8,502 sentences |
| **colony (`ColonyClassifier`, default settings)** | 0.780 | 0.584 | **0.496** | **0.606** | 7,745 cells |

The colony beats the fine-tuned and replay networks by a wide margin and edges out kNN by about 2.5 points at the end, with only
a little less memory. Honest limits: the absolute numbers are low because averaged word vectors are a weak sentence encoder (a
modern sentence encoder was not reachable from this environment, and it would raise every method); the per-group cell cap was chosen
on validation sentences and turned out to hurt here, so the final run uses no cap, and the colony then keeps almost as many cells as there are
sentences (7,745 against 8,502), so its memory saving is small on this data. One dataset, three class orders.

### Speed

`FastColony` is about 22x faster per query at equal accuracy (`benchmark_fast.py`); `route=True` trains 3-4x faster
(`benchmark_training.py`).

## Honest limits

- Not better than kNN anywhere I measured; 0.5-1 point behind on MNIST.
- The best forgetting results keep a small ring of raw samples per class (spacing). Spacing from cell centres alone was unreliable.
- Tested on MNIST and five small sensor datasets only. The dictionary was fitted on the first digits and frozen; another domain may need a refit. No GPU or large-scale test.
- The toy-problem benchmark was not re-run with the newest options (defaults unchanged: `benchmark.py` still gives its original numbers).
- Several figures come from subagent runs and were re-run on other seeds with slightly lower numbers (0.3-2 points), so treat the second decimal as noise.

## What was tried and dropped

Removed from the repo to keep it small (they are in the git history): subspace cells (no better than point cells at equal memory), a layered colony of
sensor cells, a learned linear metric (tied the baseline), a two-level patch hierarchy (worse), label-driven detector energy
(no gain), a growing dictionary for new classes (no gain), and a colony-rule version of the patch learner (tied k-means).
