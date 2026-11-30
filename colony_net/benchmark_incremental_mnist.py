"""Class-incremental MNIST: does the colony forget less than a fine-tuned network?

Five tasks arrive in order: {0,1} {2,3} {4,5} {6,7} {8,9}. Each task trains ONLY on
its own images (N_TASK random training images per task). After every task, the model
is scored on the official MNIST test images of ALL classes seen so far, with a single
head (it must choose among all seen classes; no task id is given).

Features: blur + cosine + PCA30 (metrics.py), as in benchmark_mnist.py. The PCA is
fitted on the FIRST TASK's training images only, because later classes do not exist
yet in a true continual setting. The feature map is frozen afterwards.

Methods (one configuration each, fixed without looking at the test set):
  colony x4          none / protect+power / +geometric / +geometric+rehearsal (stores no images)
  MLP fine-tune      30-128-10 ReLU MLP, minibatch SGD on the current task only
  MLP + replay 200   same, plus a class-balanced buffer of 200 REAL stored images
  kNN (all seen)     k=5, stores every training image seen so far (cannot forget)
The rehearsal amount of the colony is picked on a validation split carved from the
training images (disjoint from the task subsets, seed 0); the test set is only
scored for reporting. Validation accuracy is also computed for every method.

    python3 benchmark_incremental_mnist.py            # 3 seeds, in parallel
    python3 benchmark_incremental_mnist.py --seeds 1
"""
import argparse
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import metrics as M
import mnist
from colony import Colony

TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
N_TASK = 2500          # training images per task
N_VAL = 1000           # validation images per task (never trained on)
EPOCHS = 2             # colony epochs per task
R0, R_MIN = 0.445, 0.053          # colony radii, as in benchmark_mnist.py
COLONY = {
    "colony: none":                 dict(),
    "colony: protect+power":        dict(protect=True, decision_power=0.5),
    "colony: +geometric":           dict(protect=True, decision_power=0.5, geometric_shrink=0.5),
    "colony: +geometric+rehearsal": dict(protect=True, decision_power=0.5, geometric_shrink=0.5),
}
REHEARSE_GRID = (1.0, 2.0)         # tuned on validation; rehearse_scale fixed
REHEARSE_SCALE = 2.0
MLP_HIDDEN, MLP_LR, MLP_STEPS, MLP_BATCH, BUFFER = 128, 0.05, 600, 64, 200


class SGDMLP:
    """30-128-10 ReLU network, minibatch SGD, optional replay buffer of real samples."""

    def __init__(self, n_in, hidden=MLP_HIDDEN, n_out=10, seed=0, buffer=0):
        r = self.r = np.random.default_rng(seed)
        self.W1 = r.normal(0, np.sqrt(2 / n_in), (n_in, hidden)); self.b1 = np.zeros(hidden)
        self.W2 = r.normal(0, np.sqrt(2 / hidden), (hidden, n_out)); self.b2 = np.zeros(n_out)
        self.buffer, self.mem = buffer, {}      # mem: class -> stored images

    def _logits(self, X):
        return np.maximum(X @ self.W1 + self.b1, 0) @ self.W2 + self.b2

    def _step(self, X, Y):
        h = np.maximum(X @ self.W1 + self.b1, 0)
        p = np.exp(self._logits(X) - self._logits(X).max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        p[np.arange(len(Y)), Y] -= 1; p /= len(Y)
        dh = (p @ self.W2.T) * (h > 0)
        self.W2 -= MLP_LR * h.T @ p; self.b2 -= MLP_LR * p.sum(0)
        self.W1 -= MLP_LR * X.T @ dh; self.b1 -= MLP_LR * dh.sum(0)

    def learn_task(self, X, Y):
        old = [(x, c) for c, xs in self.mem.items() for x in xs]
        if old:
            ox = np.array([a for a, _ in old]); oy = np.array([c for _, c in old])
        for _ in range(MLP_STEPS):
            pick = self.r.integers(0, len(X), MLP_BATCH)
            xb, yb = X[pick], Y[pick]
            if old:
                rp = self.r.integers(0, len(ox), MLP_BATCH)
                xb, yb = np.vstack([xb, ox[rp]]), np.concatenate([yb, oy[rp]])
            self._step(xb, yb)
        if self.buffer:   # class-balanced buffer: equal share per class seen so far
            for c in np.unique(Y):
                self.mem[int(c)] = X[Y == c]
            per = self.buffer // len(self.mem)
            for c in self.mem:
                self.mem[c] = self.mem[c][self.r.permutation(len(self.mem[c]))[:per]]

    def predict(self, X, seen):
        z = self._logits(X)
        mask = np.full(z.shape[1], -np.inf); mask[list(seen)] = 0   # single head over seen classes
        return (z + mask).argmax(1)


def prepare(seed):
    """Per-task train subsets, per-task validation sets, test set; all in feature space."""
    Xall, Yall, Xte, Yte = mnist.load()
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for t in TASKS:
        pool = rng.permutation(np.nonzero(np.isin(Yall, t))[0])
        tr.append(pool[:N_TASK]); va.append(pool[N_TASK:N_TASK + N_VAL])
    pre = lambda X: M.cosine(M.blur(X, 1.0))
    f = M.compose(pre, M.PCA(30, 0.0).fit(pre(Xall[tr[0]])))      # PCA: first task's images only
    return [(f(Xall[i]), Yall[i]) for i in tr], [(f(Xall[i]), Yall[i]) for i in va], (f(Xte), Yte)


def knn_predict(A, B, Z, k=5):
    out = []
    for i in range(0, len(Z), 500):
        c = Z[i:i + 500]
        d2 = (c * c).sum(1)[:, None] - 2 * c @ A.T + (A * A).sum(1)[None]
        near = np.argpartition(d2, k, axis=1)[:, :k]
        out += [Counter(B[r].tolist()).most_common(1)[0][0] for r in near]
    return np.array(out)


def score(pf, X, Y, k):
    """(accuracy on all classes seen after task k, accuracy on the first task's classes)."""
    seen = [c for t in TASKS[:k + 1] for c in t]
    keep, first = np.isin(Y, seen), np.isin(Y, TASKS[0])
    return (float((np.asarray(pf(X[keep], seen)) == Y[keep]).mean()),
            float((np.asarray(pf(X[first], seen)) == Y[first]).mean()))


def run_method(name, tasks, val, test, seed, rehearse=0.0):
    res = {"val": [], "test": [], "first": []}
    if name.startswith("MLP"):
        model = SGDMLP(30, seed=seed, buffer=BUFFER if "replay" in name else 0)
    elif name.startswith("colony"):
        model = Colony(r0=R0, r_min=R_MIN, max_cells=15000, vote_k=1, route=True, seed=seed, **COLONY[name])
    sx, sy = [], []
    for k, (X, Y) in enumerate(tasks):
        if name.startswith("kNN"):
            sx.append(X); sy.append(Y)
            A, B = np.vstack(sx), np.concatenate(sy)
            pf = lambda Z, seen: knn_predict(A, B, Z)
        elif name.startswith("MLP"):
            model.learn_task(X, Y)
            pf = lambda Z, seen: model.predict(Z, seen)
        else:
            model.fit(X, Y, epochs=EPOCHS, rehearse=rehearse if "rehearsal" in name and k else 0.0,
                      rehearse_scale=REHEARSE_SCALE)
            pf = lambda Z, seen: model.predict_many(Z)
        Xv = np.vstack([v[0] for v in val[:k + 1]]); Yv = np.concatenate([v[1] for v in val[:k + 1]])
        res["val"].append(score(pf, Xv, Yv, k)[0])
        a, f1 = score(pf, test[0], test[1], k)
        res["test"].append(a); res["first"].append(f1)
    return res


def job(args):
    name, seed, rehearse = args
    t0 = time.time()
    tasks, val, test = prepare(seed)
    r = run_method(name, tasks, val, test, seed, rehearse)
    r["time"] = time.time() - t0
    return name, seed, rehearse, r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    print("selecting rehearsal amount on validation (seed 0)...", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        sel = list(pool.map(job, [("colony: +geometric+rehearsal", 0, m) for m in REHEARSE_GRID]))
    for _, _, m, r in sel:
        print(f"  rehearse={m}: validation acc after task 5 {r['val'][-1]:.3f}, average over tasks {np.mean(r['val']):.3f}")
    best = max(sel, key=lambda s: np.mean(s[3]["val"]))[2]
    print(f"  -> rehearse={best}\n", flush=True)
    methods = list(COLONY) + ["MLP fine-tune", "MLP + replay 200", "kNN (all seen)"]
    with ProcessPoolExecutor(args.workers) as pool:
        out = list(pool.map(job, [(n, s, best) for n in methods for s in range(args.seeds)]))
    print(f"TEST accuracy on all seen classes after task 1..5; first-task classes at the end; "
          f"average over tasks (mean+-std, {args.seeds} seeds)")
    print(f"{'method':30}" + "".join(f"{'T' + str(i + 1):>13}" for i in range(5)) + f"{'first@end':>13}{'average':>13}{'s/seed':>7}")
    cell = lambda a: f"{a.mean():.3f}+-{a.std():.3f}"
    for n in methods:
        rs = [r for nn, s, m, r in out if nn == n]
        T = np.array([r["test"] for r in rs]); F = np.array([r["first"][-1] for r in rs])
        print(f"{n:30}" + "".join(f"{cell(T[:, i]):>13}" for i in range(5)) + f"{cell(F):>13}{cell(T.mean(1)):>13}"
              f"{np.mean([r['time'] for r in rs]):7.0f}", flush=True)
