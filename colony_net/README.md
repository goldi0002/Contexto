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
| `spacing=0.5` | caps a new cell's radius at half the class's own sample spacing (`spacing_source='auto'`, the `ColonyClassifier` default: a class uses a ring of up to 40 recent real samples only until it has 30 cells, then measures spacing from its own cell centres and drops the ring; `'samples'` keeps the ring always) |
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

`benchmark_embeddings.py`: 77 bank-customer intents arrive in 7 groups of 11 (random order per seed, 3 seeds). Each sentence is turned
into a vector by a pretrained encoder; a model learns each group only from that group's sentences and is scored on the official test
sentences of all intents seen so far, single head. Two encoders: averaged spaCy word vectors (300 numbers, weak) and the
`all-MiniLM-L6-v2` sentence encoder (384 numbers). Test accuracy after the last group | average over the seven groups:

| method | spaCy word vectors | MiniLM sentence encoder | stored |
|---|---|---|---|
| MLP, fine-tuned only | 0.121 \| 0.286 | 0.147 \| 0.360 | |
| MLP + replay of 200 sentences | 0.237 \| 0.409 | 0.657 \| 0.794 | 200 sentences |
| kNN, all sentences | 0.471 \| 0.588 | **0.916 \| 0.945** | 8,502 sentences |
| **colony** (`ColonyClassifier`, default settings) | **0.496 \| 0.606** | 0.900 \| 0.937 | 7,745 cells / 5,960 cells |

Reading it: with a good encoder the colony keeps old intents far better than the networks (0.900 against 0.657 for replay and 0.147 for
fine-tuning), and gets within 1.6 points of kNN using about 70% as many stored vectors (5,960 cells against 8,502 sentences).
With the weak word-vector encoder it edges kNN by 2.5 points, but that is a weaker setting. So the colony does not beat kNN here;
it matches it closely at lower memory. The per-group cell cap was chosen on validation sentences and hurt in both runs, so the final runs use no cap.
One dataset, three class orders. The MiniLM run needs `onnxruntime`, `tokenizers`, `huggingface_hub` and access to huggingface.co.

### Speed

`FastColony` is about 22x faster per query at equal accuracy (`benchmark_fast.py`); `route=True` trains 3-4x faster
(`benchmark_training.py`).

## Honest limits

- Not better than kNN anywhere I measured; 0.5-1 point behind on MNIST.
- **Equal memory, kNN keeps up.** Give kNN the same number of stored vectors as the colony has cells (a random subset of the training samples) and it ties or wins: Banking77 MiniLM, 3 class orders, after the last task colony .904 (5,848 cells) vs kNN-random-same-count .906 vs kNN all 8,502 .916; class-incremental MNIST learned features, 2 seeds, colony .957-.961 (about 8,400 cells) vs kNN-random .965-.966 vs kNN all 12,500 .969-.971. So the colony's advantage is not fewer stored vectors; it is learning online without a stored dataset, no retraining, and inspectable cells.
- **Quota placement (`Colony(quota=True)`, `benchmark_quota.py`): the first equal-memory win, on Banking77 only.** Cells are placed like online per-class k-means (each class gets max_cells / classes seen; a sample is absorbed by its nearest same-class cell, which moves by 1/count; otherwise the closest pair of the class is merged). Class-incremental Banking77 MiniLM, final accuracy, soft-vote rule tuned on validation for every method, two independent 5-seed runs (the test set is the same, train split and class order change): M=1540 cells: colony .9218 +- .0013 (seeds 0-4) and .9218 +- .0019 (seeds 5-9) vs best same-memory kNN (per-class k-means, offline) .9139 / .9155 and kNN on all 8,500 vectors .9203 / .9208; M=3080: colony .9221 / .9242 vs k-means kNN .9212 / .9221 (tie); M=4235: tie. So with about 18% of the vectors it matches kNN-all and beats equal-memory kNN by ~0.7 points (about 2-3 std). Not yet shown on MNIST or other data; a separate agent's cell-class version (class-incremental, no soft rule gain) beat k-means kNN only at MNIST M=800 (+0.33). Earlier agents' negative results (LVQ, eviction, drift, boundary exemplars) are in branches only.
- **`FixedMemoryClassifier` (memory_classifier.py): the version to use when memory is capped.** One pass, hard cap on stored vectors, new classes any time, save/load, `tune_temperature(X_val, y_val)`. Same-memory results (rule/temperature chosen on validation, test seeds not used for tuning, mean +- std over 5 seeds):

  | data | cells | colony | kNN k-means (offline batch) | kNN k-means (online) | kNN random | kNN all data |
  |---|---|---|---|---|---|---|
  | MNIST learned, class-incr. | 100 | .9486 | .9509 | .9457 | .8178 | .9711 |
  | | 200 | .9555 | .9575 | .9524 | .8863 | |
  | | 400 | .9615 | .9616 | .9585 | .9254 | |
  | | 800 | .9643 | .9655 | .9626 | .9375 | |
  | | 1600 | .9675 | .9676 | .9664 | .9488 | |
  | Banking77 MiniLM, class-incr. | 1540 | .9218 | .9155 | .9143 | .8612 | .9208 |
  | | 3080 | .9242 | .9221 | .9173 | .9003 | |
  | Banking77 spaCy vectors | 800 | .4737 | .4721 | .4469 | .2579 | .5223 |
  | | 1540 | .4989 | .4936 | .4797 | .3310 | |

  Honest reading: the colony ties offline k-means kNN (which needs all data stored and a batch clustering step; the colony does one online pass with no stored data), beats the equally-online k-means kNN by 0.1-0.6 points on MNIST and 2.6-2.9 on spaCy Banking77, beats random-subset kNN by a lot, and on Banking77 MiniLM reaches kNN-all accuracy with 18% of the vectors. It does NOT beat kNN-all on MNIST (.9675 vs .9711 at 12.5% memory). The only clear win over offline k-means kNN is Banking77 MiniLM at 1,540 cells (+0.6 points, about 2.5 std). Reproduce: `benchmark_quota.py`, `benchmark_quota_mnist.py`, `ENC=spacy`.
- **Demo on a new dataset, never used in any tuning: CLINC150 (150 chatbot intents, 15,000 sentences, MiniLM vectors), `python3 demo_intents.py`.** Intents arrive in 10 groups of 15; `FixedMemoryClassifier(max_cells=1500)` (10% of the sentences) learns each group in one pass; accuracy on all intents seen so far, 3 class orders, rules/temperature tuned on validation for every kNN too: colony .937 +- .005 at the end vs kNN with all 15,000 sentences .906, kNN on per-class k-means centres (same memory, offline) .935, kNN random subset same memory .840, small net fine-tuned only .106. So: ties the best same-memory kNN, beats kNN-all by about 3 points with 10% of the vectors (many intents with 100 sentences each, so a class centre is a better summary than 5 nearest raw sentences), and never forgets the way the fine-tuned net does.
- **Harder, noisier text: 20 Newsgroups (`benchmark_newsgroups.py`, long posts, 20 topics in 5 groups of 4, MiniLM vectors, 3 class orders, test split).** Final accuracy on all topics: colony 200 vectors .653 +- .003, 1000 vectors .678 +- .003; kNN on all ~9,600 posts .693; kNN k-means same memory .657 / .673; kNN random same memory .491 / .606; small net + 200-post replay .392; fine-tuned only .180. Here the colony does NOT beat kNN-all (1.5-4 points behind) and only ties the same-memory k-means kNN, but it keeps 2-10% of the posts and the nets collapse. Overall the pattern: ties the best same-memory kNN everywhere, beats kNN-all only on data with many short examples per class (CLINC150, Banking77 MiniLM), loses to it slightly on noisy long text and MNIST.
- Spacing needs a ring of raw samples only at the start of a class. Once a class has 30 cells it measures itself from its cells and the ring is dropped ('auto'). On learned MNIST features and Banking77 this matched or slightly beat the always-on ring (MNIST class-incremental, 3 seeds, avg .983-.985 / final .961-.965 vs .979-.983 / .955-.958; Banking77 MiniLM .940/.906 with 80 raw vectors left vs .940/.903 with 3,080). On sensor series with few cells per class it costs about 1 point on average (later 0.787 vs 0.794 on learned+raw8, 0.784 vs 0.796 on raw; ItalyPowerDemand drops most); `spacing_min_cells=150` recovers it. Pure cells-only (no ring from the start) failed on sensors (GunPoint later .42 vs .92).
- Tested on MNIST and five small sensor datasets only. The dictionary was fitted on the first digits and frozen; another domain may need a refit. No GPU or large-scale test.
- The toy-problem benchmark was not re-run with the newest options (defaults unchanged: `benchmark.py` still gives its original numbers).
- Several figures come from subagent runs and were re-run on other seeds with slightly lower numbers (0.3-2 points), so treat the second decimal as noise.

## What was tried and dropped

Removed from the repo to keep it small (they are in the git history): subspace cells (no better than point cells at equal memory), a layered colony of
sensor cells, a learned linear metric (tied the baseline), a two-level patch hierarchy (worse), label-driven detector energy
(no gain), a growing dictionary for new classes (no gain), and a colony-rule version of the patch learner (tied k-means).
