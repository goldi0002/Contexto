import numpy as np
from learned_patches import PatchDictionary


def test_dictionary_learns_and_encodes_to_fixed_size():
    rng = np.random.default_rng(0)
    X = rng.random((60, 784))
    d = PatchDictionary(k=6, K=8, grid=3, mode="growth", alpha=1.0, pool="max",
                        n_patches=3000, iters=3).fit(X)
    E = d.encode(X[:10])
    assert E.shape == (10, 8 * 9)
    assert np.isfinite(E).all() and (E >= 0).all()

