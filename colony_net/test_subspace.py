import datasets as D
from colony import Colony
from subspace import SubspaceColony


def test_subspace_cells_trace_spirals_with_far_fewer_cells():
    Xtr, Ytr, Xte, Yte = D.split(*D.spirals(noise=0.03))
    point = Colony(max_cells=400, vote_k=1).fit(Xtr, Ytr, epochs=15)
    sub = SubspaceColony(dirs=1, lam=0.2, r0=0.25, r_min=0.02, max_cells=400).fit(Xtr, Ytr, epochs=8)
    assert sub.accuracy(Xte, Yte) > 0.98
    assert sub.n < point.n / 3          # each cell is a line segment, not a point


def test_cell_learns_the_direction_its_class_varies_along():
    import numpy as np
    rng = np.random.default_rng(0)
    t = rng.uniform(-1, 1, 300)
    X = np.stack([t, 0.02 * rng.normal(size=300)], axis=1)   # a class that varies along x only
    c = SubspaceColony(dirs=1, lam=0.05, r0=2.0, max_cells=5).fit(X, [0] * 300, epochs=3)
    u = c.U[0, 0]
    assert abs(u[0]) > 0.95            # learned direction points along x
    assert c.predict([0.9, 0.0]) == 0 and c._dist2(np.array([[0.9, 0.0]]))[0, 0] < 0.05
