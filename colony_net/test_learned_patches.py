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


def test_colony_native_dictionary_is_drop_in_and_respects_budget():
    from colony_patches import ColonyPatches
    rng = np.random.default_rng(1)
    X = rng.random((60, 784))
    d = ColonyPatches(K=8, n_patches=3000, lr_min=0.05, spread=0.8, inhibit=0.01).fit(X)
    E = d.encode(X[:10])
    assert E.shape[0] == 10 and E.shape[1] % 9 == 0 and E.shape[1] // 9 <= 8
    assert np.isfinite(E).all()
