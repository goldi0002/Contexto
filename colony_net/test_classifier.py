import numpy as np
from classifier import ColonyClassifier


def blobs(rng, centers, n=80, spread=0.3):
    X = np.vstack([rng.normal(c, spread, size=(n, len(c))) for c in centers])
    y = [i for i in range(len(centers)) for _ in range(n)]
    return X, y


def test_learns_new_classes_later_without_forgetting_old_ones():
    rng = np.random.default_rng(0)
    centers = [[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 4]]
    X, y = blobs(rng, centers)
    names = ["a", "b", "c", "d"]
    y = [names[i] for i in y]
    first = [i for i, lab in enumerate(y) if lab in ("a", "b")]
    later = [i for i, lab in enumerate(y) if lab in ("c", "d")]
    clf = ColonyClassifier(max_cells=300, budget=40)
    clf.partial_fit(X[first], [y[i] for i in first])
    clf.partial_fit(X[later], [y[i] for i in later])
    assert set(clf.classes_) == set(names)
    assert clf.score(X, y) > 0.95
    assert clf.score(X[first], [y[i] for i in first]) > 0.95


def test_explain_memory_and_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    X, y = blobs(rng, [[0, 0], [3, 3]])
    clf = ColonyClassifier(max_cells=200).fit(X, y)
    e = clf.explain(X[0])
    assert e["label"] == clf.predict(X[:1])[0] and e["radius"] > 0
    m = clf.memory()
    assert m["cells"] > 0 and m["numbers_in_cells"] == m["cells"] * 3
    clf.save(tmp_path / "m.npz")
    again = ColonyClassifier.load(tmp_path / "m.npz")
    assert again.predict(X) == clf.predict(X)
    again.partial_fit(X[:20], y[:20])          # a loaded model can keep learning
