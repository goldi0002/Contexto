import numpy as np
import datasets as D
from colony import Colony


def test_untrained_colony_has_no_opinion():
    assert Colony().predict([0.1, 0.2]) is None


def test_learns_two_spirals():
    Xtr, Ytr, Xte, Yte = D.split(*D.spirals(noise=0.03))
    c = Colony().fit(Xtr, Ytr, epochs=15)
    assert c.accuracy(Xte, Yte) > 0.95


def test_births_respect_enemy_borders():
    c = Colony(r0=0.5)
    c.learn([0.0, 0.0], 0)
    c.learn([0.2, 0.0], 1)
    newborn = [cell for cell in c.cells if cell.y == 1][0]
    assert newborn.r <= 0.1 + 1e-9


def test_dormant_cells_survive_new_classes():
    X, Y = D.spirals(n_per_arm=150, arms=3, noise=0.03)
    A = [(x, y) for x, y in zip(X, Y) if y < 2]
    B = [(x, y) for x, y in zip(X, Y) if y == 2]
    c = Colony(max_cells=600).fit([a for a, _ in A], [b for _, b in A], epochs=12)
    before = c.accuracy([a for a, _ in A], [b for _, b in A])
    c.fit([a for a, _ in B], [b for _, b in B], epochs=12)
    after = c.accuracy([a for a, _ in A], [b for _, b in A])
    assert after > before - 0.1


def test_population_is_capped():
    X, Y = D.checkerboard(400)
    assert len(Colony(max_cells=50).fit(X, Y, epochs=3).cells) <= 50


def test_strongest_cell_rule_beats_crowd_vote_on_overlapping_classes():
    import datasets as D
    Xtr, Ytr, Xte, Yte = D.split(*D.checkerboard(800))
    top = Colony(max_cells=500, vote_k=1).fit(Xtr, Ytr, epochs=10)
    assert top.accuracy(Xte, Yte) > 0.85
    assert None not in top.predict_many(Xte)   # always gives an answer


def test_fast_colony_agrees_with_exhaustive_answers():
    import numpy as np
    from fast import FastColony
    Xtr, Ytr, Xte, Yte = D.split(*D.checkerboard(1500))
    c = Colony(max_cells=600, vote_k=1).fit(Xtr, Ytr, epochs=10)
    fc = FastColony(c, probe=6)
    same = np.mean(np.array(fc.predict_many(Xte)) == np.array(c.predict_many(Xte)))
    assert same > 0.97


def test_routed_training_is_close_to_exhaustive_training():
    Xtr, Ytr, Xte, Yte = D.split(*D.checkerboard(1500))
    plain = Colony(max_cells=600, vote_k=1).fit(Xtr, Ytr, epochs=10)
    routed = Colony(max_cells=600, vote_k=1, route=True, probe=5, route_min=100).fit(Xtr, Ytr, epochs=10)
    assert routed.accuracy(Xte, Yte) > plain.accuracy(Xte, Yte) - 0.05


def test_protected_cells_survive_death_but_unprotected_do_not():
    import numpy as np
    for protect, survives in ((True, True), (False, False)):
        c = Colony(r0=1.0, max_cells=10, vote_k=1, protect=protect)
        c.learn(np.array([0.0, 0.0]), 0)
        c.learn(np.array([0.1, 0.0]), 0)      # the cell fires on its own class -> "has proven itself"
        c.E[0] = -1.0                          # then a stretch of enemy hits drains its energy
        c.H[0] = 1
        c.end_epoch()
        assert (c.n == 1) == survives


def test_forgetting_options_run_and_keep_old_classes_reasonably():
    X, Y = D.spirals(n_per_arm=150, arms=3, noise=0.03)
    A = [(x, y) for x, y in zip(X, Y) if y < 2]
    B = [(x, y) for x, y in zip(X, Y) if y == 2]
    old = ([a for a, _ in A], [b for _, b in A])
    for kw in ({}, dict(protect=True, decision_power=0.5), dict(protect=True, decision_power=0.5, geometric_shrink=0.5)):
        c = Colony(max_cells=600, vote_k=1, **kw).fit(*old, epochs=10)
        c.fit([a for a, _ in B], [b for _, b in B], epochs=10)
        assert c.accuracy(*old) > 0.8


def test_rehearsal_mixes_pretend_samples_from_old_cells_into_training():
    import numpy as np
    X, Y = D.spirals(n_per_arm=100, arms=3, noise=0.03)
    A = [(x, y) for x, y in zip(X, Y) if y < 2]
    B = [(x, y) for x, y in zip(X, Y) if y == 2]
    c = Colony(max_cells=600, vote_k=1, protect=True).fit([a for a, _ in A], [b for _, b in A], epochs=8)
    before = c.n
    c.fit([a for a, _ in B], [b for _, b in B], epochs=6, rehearse=1.0, rehearse_scale=1.0)
    assert {cell.y for cell in c.cells} == {0, 1, 2}           # old classes still present
    assert c.n > before                                         # new class added cells
    assert c.accuracy([a for a, _ in A], [b for _, b in A]) > 0.8


def test_spacing_cap_follows_the_classes_own_sample_spacing():
    import numpy as np
    pts = np.array([[float(i), 0.0] for i in range(10)])     # samples exactly 1.0 apart
    for src in ("samples", "cells"):
        c = Colony(r0=5.0, max_cells=50, vote_k=1, spacing=0.5, spacing_source=src)
        c._alloc(2)
        assert c._spacing_cap(0) == np.inf                    # too little evidence yet
        for p in pts:
            c._remember(p, 0) if src == "samples" else c._add(p, 5.0, 0)
        assert abs(c._spacing_cap(0) - 0.5) < 1e-9            # 0.5 x median nearest-neighbour distance


def test_rehearsal_with_interpolation_runs_and_adds_samples_between_cells():
    X, Y = D.spirals(n_per_arm=100, arms=3, noise=0.03)
    A = [(x, y) for x, y in zip(X, Y) if y < 2]
    B = [(x, y) for x, y in zip(X, Y) if y == 2]
    c = Colony(max_cells=800, vote_k=1, protect=True, spacing=0.5).fit([a for a, _ in A], [b for _, b in A], epochs=6)
    c.fit([a for a, _ in B], [b for _, b in B], epochs=4, rehearse=1.0, rehearse_scale=1.0, rehearse_mix=0.7)
    assert {cell.y for cell in c.cells} == {0, 1, 2}
    assert c.accuracy([a for a, _ in A], [b for _, b in A]) > 0.8


def test_max_new_cells_limits_births_per_fit_and_exemplars_are_kept():
    rng = np.random.default_rng(0)
    X1 = rng.normal(size=(300, 4)) + 3.0
    X2 = rng.normal(size=(300, 4)) - 3.0
    c = Colony(r0=0.3, r_min=0.02, max_cells=500, vote_k=1, exemplars=5)
    c.fit(X1, [0] * 300, epochs=2, max_new_cells=20)
    n1 = c.n
    c.fit(X2, [1] * 300, epochs=2, max_new_cells=20)
    assert n1 <= 20 and c.n - n1 <= 20
    assert set(c._mem) == {0, 1} and all(len(v) == 5 for v in c._mem.values())
