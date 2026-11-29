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
| `metrics.py` | distance measures as input transforms: blur, cosine, PCA |
| `baselines.py` | kNN and a normal backprop network, for honest comparison |
| `datasets.py`, `sequences.py`, `mnist.py` | toy 2-D data, motif sequences, MNIST download/loader |
| `benchmark.py`, `benchmark_mnist.py` | the two benchmarks |
| `test_*.py` | 10 tests |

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

## Honest conclusion

The colony is not a standard neural network, and not a better one. It is closest to
a self-organising, compressed nearest-neighbour memory. It matches kNN at equal
memory but does not beat it, and it learns no features of its own except in the
layered version on suitable data. Its real strengths are training without
backpropagation, learning new classes without forgetting, and decisions you can
inspect (each answer points to one cell).
