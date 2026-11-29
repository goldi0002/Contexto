"""Colony vs kNN vs an online neural network on real sensor time series.

Three tests, each repeated over 10 random orderings of the data:

  1. Streaming: samples arrive one at a time. Each is predicted *before* the model
     sees its label, then learned (test-then-train). We report accuracy over the
     whole stream and over its second half.
  2. New classes later: learn half of the classes, then ONLY the other half.
     Report accuracy on the first half's classes (judged among ALL classes) and
     compare with the same model trained on everything together; the gap is
     what was forgotten. kNN stores every sample, so it cannot forget.
  3. Unfamiliar signals: after learning half of the classes, how well can each
     method tell never-seen classes from familiar ones (AUROC; 0.5 = chance)?
     Colony score: how weakly the strongest cell fires. kNN score: distance to the
     nearest stored sample.

    python3 benchmark_sensors.py
"""
import numpy as np

import sensors
from baselines import OnlineMLP
from colony import Colony

SEEDS = 10


def make_colony(X0, cap=3000):
    """Radius settings come from the first 30 arrivals only (no peeking at the future)."""
    s = X0[:30]
    d = np.sqrt(((s[:, None] - s[None]) ** 2).sum(2))
    med = float(np.median(d[d > 0]))
    return Colony(r0=0.5 * med, r_min=0.06 * med, max_cells=cap, vote_k=1)


def knn_predict(store_X, store_Y, x):
    if not store_X:
        return -1
    d = ((np.array(store_X) - x) ** 2).sum(1)
    return store_Y[int(d.argmin())]


def auroc(pos, neg):
    """Probability that a random positive scores higher than a random negative."""
    s = np.concatenate([pos, neg])
    ranks = s.argsort().argsort() + 1
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def streaming(X, Y, seed):
    order = np.random.default_rng(seed).permutation(len(X))
    X, Y = X[order], Y[order]
    col, mlp = make_colony(X), OnlineMLP(X.shape[1], int(Y.max()) + 1, seed=seed)
    kx, ky, hits = [], [], {"colony": [], "kNN": [], "online MLP": []}
    for x, y in zip(X, Y):
        hits["colony"].append(col.predict(x) == y)
        hits["kNN"].append(knn_predict(kx, ky, x) == y)
        hits["online MLP"].append(mlp.predict(x) == y)
        col.learn(x, y)
        kx.append(x), ky.append(y)
        mlp.learn(x, y)
    return {k: (np.mean(v), np.mean(v[len(v) // 2:])) for k, v in hits.items()}


def split_classes(X, Y, seed):
    rng = np.random.default_rng(seed)
    classes = rng.permutation(int(Y.max()) + 1)
    old = set(classes[:max(1, len(classes) // 2)].tolist())
    idx = rng.permutation(len(X))
    cut = int(0.7 * len(X))
    tr, te = idx[:cut], idx[cut:]
    in_old = np.array([y in old for y in Y])
    return tr, te, in_old


def continual(X, Y, seed):
    tr, te, in_old = split_classes(X, Y, seed)
    A, B = tr[in_old[tr]], tr[~in_old[tr]]
    teA = te[in_old[te]]
    if len(teA) == 0 or len(B) == 0:
        return None
    n = int(Y.max()) + 1
    col, mlp = make_colony(X[A]), OnlineMLP(X.shape[1], n, seed=seed)
    col.fit(X[A], Y[A], epochs=3)
    mlp.fit(X[A], Y[A], epochs=3, seed=seed)
    col.fit(X[B], Y[B], epochs=3)                   # the old classes never appear again
    mlp.fit(X[B], Y[B], epochs=3, seed=seed)
    col_j, mlp_j = make_colony(X[tr]), OnlineMLP(X.shape[1], n, seed=seed)
    col_j.fit(X[tr], Y[tr], epochs=3)               # reference: everything at once
    mlp_j.fit(X[tr], Y[tr], epochs=3, seed=seed)
    knn = float(np.mean([knn_predict(list(X[tr]), list(Y[tr]), x) == y for x, y in zip(X[teA], Y[teA])]))
    return (col.accuracy(X[teA], Y[teA]), col_j.accuracy(X[teA], Y[teA]),
            mlp.accuracy(X[teA], Y[teA]), mlp_j.accuracy(X[teA], Y[teA]), knn)


def novelty(X, Y, seed):
    tr, te, in_old = split_classes(X, Y, seed)
    A = tr[in_old[tr]]
    known, unknown = te[in_old[te]], te[~in_old[te]]
    if len(known) < 2 or len(unknown) < 2:
        return None
    col = make_colony(X[A])
    col.fit(X[A], Y[A], epochs=3)
    cs = lambda idx: -col._activations(X[idx]).max(1)          # weak firing = unfamiliar
    ks = lambda idx: np.sqrt(((X[idx][:, None] - X[A][None]) ** 2).sum(2).min(1))
    return auroc(cs(unknown), cs(known)), auroc(ks(unknown), ks(known))


def mean_std(v):
    return f"{np.mean(v):.3f} ±{np.std(v):.3f}"


for name in sensors.NAMES:
    X, Y, classes = sensors.load(name)
    print(f"\n=== {name}: {len(X)} series, {len(classes)} classes, {X.shape[1]} features ===")
    runs = [streaming(X, Y, s) for s in range(SEEDS)]
    print("1. Streaming (test-then-train), accuracy over whole stream / second half")
    for m in ("colony", "kNN", "online MLP"):
        print(f"   {m:11} {mean_std([r[m][0] for r in runs])}  /  {mean_std([r[m][1] for r in runs])}")
    cont = [r for r in (continual(X, Y, s) for s in range(SEEDS)) if r]
    if cont:
        print("2. Learn half the classes, then only the other half: accuracy on the first half's classes")
        print("   (one-after-the-other  vs  trained on everything together)")
        print(f"   colony      {mean_std([c[0] for c in cont])}  vs  {mean_std([c[1] for c in cont])}")
        print(f"   online MLP  {mean_std([c[2] for c in cont])}  vs  {mean_std([c[3] for c in cont])}")
        print(f"   kNN (stores everything, cannot forget)   {mean_std([c[4] for c in cont])}")
    nov = [r for r in (novelty(X, Y, s) for s in range(SEEDS)) if r]
    if nov:
        print("3. Spotting never-seen classes (AUROC, 0.5 = chance)")
        print(f"   colony      {mean_std([n[0] for n in nov])}")
        print(f"   kNN         {mean_std([n[1] for n in nov])}")
