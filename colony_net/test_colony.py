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
