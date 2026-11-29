"""Handwritten digits: 1797 real 8x8 images (public dataset from scikit-learn,
originally the UCI optical-recognition-of-handwritten-digits test set)."""
import csv
import gzip
import os
import random

PATH = os.path.join(os.path.dirname(__file__), "data", "digits.csv.gz")


def load():
    X, Y = [], []
    with gzip.open(PATH, "rt") as f:
        for row in csv.reader(f):
            X.append([float(v) / 16.0 for v in row[:-1]])
            Y.append(int(float(row[-1])))
    return X, Y


def split3(X, Y, n_train=1000, n_val=300, seed=0):
    idx = list(range(len(X)))
    random.Random(seed).shuffle(idx)
    parts = (idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:])
    return [([X[i] for i in p], [Y[i] for i in p]) for p in parts]


def patches2d(img, k=3):
    """All k x k windows of a flat 8x8 image, each flattened."""
    return [[img[(r + dr) * 8 + c + dc] for dr in range(k) for dc in range(k)]
            for r in range(8 - k + 1) for c in range(8 - k + 1)]


def grid_regions(side=6, parts=2):
    """Split a side x side grid of patches into parts x parts blocks of indices."""
    edges = [round(i * side / parts) for i in range(parts + 1)]
    return [[r * side + c for r in range(edges[i], edges[i + 1]) for c in range(edges[j], edges[j + 1])]
            for i in range(parts) for j in range(parts)]
