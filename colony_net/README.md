# Colony network

A small learning system with no layers and no backpropagation: a population of **cells** (centre, class, energy).
It learns online, new classes can arrive at any time, old ones are not forgotten, and every decision can be traced to one cell.

**What it is and is not.** A continual-learning memory for classification, meant to sit on top of fixed features
(image patch features, or embeddings from a pretrained model). It is not a language model, it does not generate
or predict numbers, and it does **not** beat kNN that stores all data on accuracy everywhere. See "Results".

## Files

| file | what |
|---|---|
| `memory_classifier.py` | **`FixedMemoryClassifier`**: one pass, hard cap on stored vectors, soft vote. Use this when memory is capped |
| `classifier.py` | `ColonyClassifier`: the general interface (budgets, exemplars, `explain`, save/load) |
| `colony.py` | the colony itself and its opt-in options |
| `learned_patches.py` | learned image features (patch detectors, no backprop) |
| `metrics.py`, `mnist.py`, `datasets.py` | PCA/cosine helpers, MNIST loader, toy data for the tests |
| `demo_intents.py` | demo: 150 chatbot intents learned in groups (CLINC150) |
| `benchmark_*.py` | one script per result below |
| `test_*.py` | 19 tests (`python3 -m pytest -q`) |

Run from `colony_net/`. `pip install -r requirements.txt` installs what the core and the tests need; the benchmark scripts and demos also need `pip install -r requirements-text.txt` (the MiniLM encoder via onnxruntime, tokenizers, huggingface_hub, and spaCy for the word-vector runs). Datasets and embeddings are downloaded once into `data/` (git-ignored).

## Using it

```python
from memory_classifier import FixedMemoryClassifier

clf = FixedMemoryClassifier(max_cells=1500)        # at most 1,500 stored vectors, however much data arrives
clf.partial_fit(X_first, y_first)                  # any time; new labels allowed; one pass
clf.partial_fit(X_later, y_later)
clf.tune_temperature(X_val, y_val)                 # once, on a few held-out samples (0.03 MNIST, 0.1 Banking77)
clf.predict(X)
clf.save("m.npz"); clf = FixedMemoryClassifier.load("m.npz")
```

How it works: every class gets `max_cells / classes seen` cells. A sample moves its nearest same-class cell (running mean);
if the class is full, its two closest cells merge to make room. Prediction is a soft vote over all cells,
`score(class) = sum exp(-(d2 - d2_min) / T)`. Inputs should be roughly unit length (`normalize=True` does it).

`ColonyClassifier` is the older general interface (births, energy, death; `max_cells`, `budget`, `exemplars`, `explain`).

## Results

All numbers are on held-out test data, with every baseline's settings (k, soft-vote temperature) chosen on a validation split.
"Same memory" means the baseline stores exactly as many vectors as the colony has cells.

**Class-incremental (new classes arrive in groups, single head, no task id), final accuracy over all classes:**

| data | colony | memory | kNN k-means (offline, same mem.) | kNN random (same mem.) | kNN all data | fine-tuned net |
|---|---|---|---|---|---|---|
| CLINC150, 150 intents, MiniLM | .937 | 1,500 | .935 | .840 | .906 (15,000) | .106 |
| Banking77, 77 intents, MiniLM | .922 | 1,540 | .916 | .861 | .921 (8,500) | .147 |
| Banking77, 77 intents, spaCy vectors | .499 | 1,540 | .494 | .331 | .522 | .121 |
| MNIST, learned patch features | .968 | 1,600 | .968 | .949 | .971 (12,500) | n/a |
| 20 Newsgroups, MiniLM | .678 | 1,000 | .673 | .606 | .693 (9,600) | .180 |

Scripts: `demo_intents.py`, `benchmark_quota.py` (`ENC=spacy` for spaCy), `benchmark_quota_mnist.py`, `benchmark_newsgroups.py`.

What this shows:
- It matches the best same-memory kNN (which needs all the data and a batch clustering step; the colony does one online pass), and beats random-subset kNN by a lot.
- It beats kNN on all data when there are many short examples per class (CLINC150 by about 3 points, Banking77 MiniLM by about 0.1-0.6) with 10-18% of the vectors.
- It is behind kNN on all data on MNIST (about 0.3 points) and on long noisy text (1.5-4 points).
- Networks fine-tuned on each new group collapse (10-18%), even with a 200-sample replay buffer (20 Newsgroups .392, Banking77 .657).

## What did not work (so nobody repeats it)

Tested against same-memory kNN with 3-5 seeds; none beat the best kNN on per-class k-means centres, and the code is not kept in the repo:
LVQ-style cell updates (+2-4 points over the old colony, still 3-10 behind k-means kNN), top-k soft vote on the old colony cells
(+2.5, still behind), eviction/merge rules for fixed-memory streams, boundary exemplars, drifting data (sliding-window kNN wins),
spacing from cell centres alone (fails when classes are small), multi-size patches (+0.2), shifted training copies and test-time shifts (no real gain).
Farthest-point (k-center) coresets as the cell selector also lose, and get worse as topics pile up: 20 Newsgroups, 1,000 cells, 3 seeds, final
.582 after five groups (per group .862 .762 .676 .621 .582) against .676 for per-class k-means centres, .606 for a random subset and .678 for the
colony in the same runs (`benchmark_newsgroups.py` prints the row). k-center greedily keeps the odd corners of a class, which are the worst points
to vote with; averaged centres beat them at equal memory.
Older sensor-series, speed and toy-problem experiments were removed to keep the repo small; they are in git history.

## Options in `colony.py` (all off by default)

`vote_k=1` strongest cell decides; `protect`, `decision_power=0.5` (protected cells, large cells win less); `spacing=0.5` with
`spacing_source='auto'` (caps a newborn's radius from the class's own sample spacing; uses a ring of up to 40 raw samples only until the class has 30 cells);
`route=True` (fast training); `exemplars=m` and `fit(..., max_new_cells=b)` (replayed real samples, per-fit cell budget);
`rehearse*`, `geometric_shrink`; `quota=True` with `quota_gate` (the placement `FixedMemoryClassifier` uses).

## Limits

- Needs good fixed features; it does not learn features end to end.
- Class quotas assume classes are roughly balanced.
- Soft-vote temperature is data dependent: call `tune_temperature` on a few validation samples.
- Tested only on image digits, sensor series, and text embeddings, never on a production workload.
