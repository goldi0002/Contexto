import numpy as np
from memory_classifier import FixedMemoryClassifier


def blobs(rng, n, labels):
    centres = {l: rng.normal(size=8) * 3 for l in labels}
    X = np.vstack([centres[l] + rng.normal(size=(n, 8)) * 0.4 for l in labels])
    return X, [l for l in labels for _ in range(n)], centres


def test_learns_new_classes_later_and_respects_the_memory_cap(tmp_path):
    rng = np.random.default_rng(0)
    X, y, centres = blobs(rng, 200, ["a", "b", "c", "d"])
    clf = FixedMemoryClassifier(max_cells=40)
    clf.partial_fit(X[:400], y[:400])
    clf.partial_fit(X[400:], y[400:])                       # c and d arrive later
    assert clf.memory()["cells"] <= 40
    assert clf.score(X, y) > 0.95
    path = tmp_path / "m.npz"; clf.save(path)
    again = FixedMemoryClassifier.load(path)
    assert again.predict(X[::37]) == clf.predict(X[::37])
    clf.save(tmp_path / "noext")
    assert FixedMemoryClassifier.load(tmp_path / "noext").predict(X[::37]) == clf.predict(X[::37])
    assert again.tune_temperature(X[::5], y[::5]) in (0.01, 0.03, 0.1, 0.3)
