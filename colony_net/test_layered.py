import sequences as S
from layered import LayeredColony


def test_finds_the_motifs_and_classifies():
    Xtr, Ytr = S.make(300, seed=1)
    Xte, Yte = S.make(300, seed=2)
    lc = LayeredColony().fit(Xtr, Ytr)
    found = {"".join(str(round(v)) for v in p) for p in lc.discovered()}
    assert found == {"11011", "01110"}
    assert lc.accuracy(Xte, Yte) > 0.97


def test_motif_found_at_any_position():
    Xtr, Ytr = S.make(300, seed=1)
    lc = LayeredColony().fit(Xtr, Ytr)
    seq = [0.0] * 20
    seq[13:18] = [1, 1, 0, 1, 1]
    assert lc.predict(seq) == 1


def test_no_useful_features_falls_back_to_majority():
    import random
    rng = random.Random(0)
    X = [[float(rng.randint(0, 1)) for _ in range(12)] for _ in range(200)]
    Y = [rng.randint(0, 1) for _ in range(200)]
    lc = LayeredColony().fit(X, Y)
    assert lc.predict(X[0]) in (0, 1)


def test_region_pooling_keeps_position_information():
    import digits as G
    X, Y = G.load()
    (Xtr, Ytr), _, (Xte, Yte) = G.split3(X, Y, n_train=600, n_val=100)
    from colony import Colony
    from layered import LayeredColony, Sensor

    def build(parts):
        return LayeredColony(
            patcher=lambda im: G.patches2d(im, 3),
            regions=G.grid_regions(6, parts) if parts > 1 else None,
            sensor=Sensor(r=0.8, max_cells=80), head=Colony(r0=1.5, r_min=0.2, max_cells=500),
            selection="anova", max_features=150).fit(Xtr, Ytr, epochs=6)

    assert build(3).accuracy(Xte, Yte) > build(1).accuracy(Xte, Yte)
