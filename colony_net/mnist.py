"""MNIST: 70,000 real 28x28 handwritten digits (60k train, 10k test).

Downloaded once into data/mnist/ (git-ignored) from a public mirror.
"""
import gzip
import os
import urllib.request

import numpy as np

DIR = os.path.join(os.path.dirname(__file__), "data", "mnist")
BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
         "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]


def _fetch(name):
    path = os.path.join(DIR, name)
    if not os.path.exists(path):
        os.makedirs(DIR, exist_ok=True)
        urllib.request.urlretrieve(BASE + name, path)
    return path


def _images(name):
    with gzip.open(_fetch(name)) as f:
        return np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)


def _labels(name):
    with gzip.open(_fetch(name)) as f:
        return np.frombuffer(f.read(), np.uint8, offset=8)


def load():
    """Returns (Xtrain, Ytrain, Xtest, Ytest); X is float32 in [0, 1], shape (n, 784)."""
    Xtr, Ytr = _images(FILES[0]), _labels(FILES[1])
    Xte, Yte = _images(FILES[2]), _labels(FILES[3])
    return (Xtr / np.float32(255), Ytr.astype(np.int64),
            Xte / np.float32(255), Yte.astype(np.int64))


def patches(img, k=5, stride=2):
    """All k x k windows of a flat 28x28 image, as a (n_patches, k*k) array."""
    im = img.reshape(28, 28)
    rows = range(0, 28 - k + 1, stride)
    return np.array([im[r:r + k, c:c + k].ravel() for r in rows for c in rows])


def grid_regions(parts, k=5, stride=2):
    """Split the patch grid into parts x parts blocks of patch indices."""
    side = len(range(0, 28 - k + 1, stride))
    edges = [round(i * side / parts) for i in range(parts + 1)]
    return [[r * side + c for r in range(edges[i], edges[i + 1]) for c in range(edges[j], edges[j + 1])]
            for i in range(parts) for j in range(parts)]
