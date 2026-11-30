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


def test_predict_with_vote_k_none_falls_back_to_the_nearest_cell():
    rng = np.random.default_rng(7)
    X, y = blobs(rng, [[0, 0, 0], [3, 0, 0]], n=80, spread=0.4)
    clf = ColonyClassifier(vote_k=None, budget=40).fit(X, y)
    far = np.array([[50.0, 0.0, 0.0], [-40.0, 0.0, 0.0]])   # outside every cell's radius
    assert clf.colony.predict_many(far) == [None, None]    # no cell fires...
    assert clf.predict(far) == [1, 0]                       # ...so the nearest cell decides
    assert clf.predict(X) == clf.predict(X)


def test_saved_model_keeps_its_options_and_loads_without_the_npz_suffix(tmp_path):
    rng = np.random.default_rng(3)
    X, y = blobs(rng, [[0, 0, 0], [1.5, 0, 0]], n=120, spread=1.0)
    y = ["a" if v == 0 else "b" for v in y]
    clf = ColonyClassifier(max_cells=200, budget=30, vote_k=5, spacing=None,
                           protect=False, decision_power=1.0, r_min=0.01).fit(X, y)
    clf.save(tmp_path / "model")               # savez appends .npz, load finds it again
    again = ColonyClassifier.load(tmp_path / "model")
    assert again.colony.vote_k == 5 and again.colony.spacing is None
    assert again.colony.protect is False and again.colony.decision_power == 1.0
    assert abs(again.colony.r_min - 0.01) < 1e-12
    assert again.budget == 30 and again.max_cells == 200
    assert np.array_equal(again.colony.C[:again.colony.n], clf.colony.C[:clf.colony.n])
    assert again.predict(X) == clf.predict(X)
