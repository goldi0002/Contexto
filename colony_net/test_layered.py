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


def _blob_images(n, seed):
    """8x8 images with one bright 3x3 blob: class 0 on the left half, class 1 on the right."""
    import random
    rng = random.Random(seed)
    X, Y = [], []
    for i in range(n):
        y = i % 2
        img = [rng.random() * 0.1 for _ in range(64)]
        r, c = rng.randrange(6), rng.randrange(3) + 3 * y
        for dr in range(3):
            for dc in range(3):
                img[(r + dr) * 8 + c + dc] = 1.0
        X.append(img)
        Y.append(y)
    return X, Y


def test_region_pooling_keeps_position_information():
    import numpy as np
    from colony import Colony
    from layered import LayeredColony, Sensor

    def patcher(img):
        im = np.array(img).reshape(8, 8)
        return np.array([im[r:r + 3, c:c + 3].ravel() for r in range(6) for c in range(6)])

    left = [r * 6 + c for r in range(6) for c in range(3)]
    right = [r * 6 + c for r in range(6) for c in range(3, 6)]
    Xtr, Ytr = _blob_images(200, 1)
    Xte, Yte = _blob_images(200, 2)

    def build(regions):
        return LayeredColony(patcher=patcher, regions=regions, sensor=Sensor(r=0.8, max_cells=20),
                             head=Colony(r0=0.5, r_min=0.05, max_cells=300),
                             selection="anova", max_features=20).fit(Xtr, Ytr, epochs=5)

    with_regions = build([left, right]).accuracy(Xte, Yte)     # knows where the blob is
    whole_image = build(None).accuracy(Xte, Yte)               # only knows that patterns exist
    assert with_regions > 0.95
    assert with_regions > whole_image + 0.05
