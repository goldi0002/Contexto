"""Binary sequences where the class depends on which motif appears, anywhere."""
import random

MOTIFS = {1: [1, 1, 0, 1, 1], 2: [0, 1, 1, 1, 0]}


def contains(seq, motif):
    m = len(motif)
    return any(seq[i:i + m] == motif for i in range(len(seq) - m + 1))


def make(n, length=20, classes=(0, 1, 2), seed=0):
    """Class 0: no motif. Class c: contains motif c and none of the others."""
    rng = random.Random(seed)
    X, Y = [], []
    while len(X) < n:
        c = classes[len(X) % len(classes)]
        s = [rng.randint(0, 1) for _ in range(length)]
        if c:
            m = MOTIFS[c]
            pos = rng.randrange(length - len(m) + 1)
            s[pos:pos + len(m)] = m
        ok = all(contains(s, MOTIFS[k]) == (k == c) for k in MOTIFS)
        if ok:
            X.append([float(b) for b in s])
            Y.append(c)
    return X, Y
