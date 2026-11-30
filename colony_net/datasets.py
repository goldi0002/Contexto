import math
import random


def spirals(n_per_arm=200, arms=2, noise=0.04, seed=0):
    rng = random.Random(seed)
    X, Y = [], []
    for arm in range(arms):
        for i in range(n_per_arm):
            t = 0.15 + 0.85 * i / n_per_arm
            ang = 3.5 * math.pi * t + 2 * math.pi * arm / arms
            X.append([t * math.cos(ang) + rng.gauss(0, noise),
                      t * math.sin(ang) + rng.gauss(0, noise)])
            Y.append(arm)
    return X, Y


def checkerboard(n=800, cells=4, noise=0.0, seed=0):
    rng = random.Random(seed)
    X, Y = [], []
    for _ in range(n):
        x, y = rng.uniform(-1, 1), rng.uniform(-1, 1)
        label = (int((x + 1) / 2 * cells) + int((y + 1) / 2 * cells)) % 2
        if rng.random() < noise:
            label = 1 - label
        X.append([x, y])
        Y.append(label)
    return X, Y


def split(X, Y, test_frac=0.4, seed=1):
    idx = list(range(len(X)))
    random.Random(seed).shuffle(idx)
    k = int(len(idx) * (1 - test_frac))
    tr, te = idx[:k], idx[k:]
    return ([X[i] for i in tr], [Y[i] for i in tr],
            [X[i] for i in te], [Y[i] for i in te])
