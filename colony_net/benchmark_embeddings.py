"""Learning new intents one group at a time, on embeddings from a pretrained text model.

Banking77 (77 bank-customer intents; PolyAI, downloaded from GitHub). Each sentence is turned into a
300-number vector by a pretrained model (spaCy en_core_web_md word vectors, averaged over the sentence) and
scaled to unit length. The 77 intents (in a random order per seed) arrive in 7 tasks of 11 new intents; each task trains
ONLY on its own sentences, and after every task the model is scored on the official test sentences of ALL
intents seen so far, single head, no task id.

Methods: colony (ColonyClassifier, with and without a per-task cell cap), kNN (stores every sentence),
MLP fine-tuned only, MLP with a 200-sentence replay buffer. The cap is chosen on a validation split taken from the training set.

Encoders: --encoder spacy (default) or --encoder minilm (all-MiniLM-L6-v2 sentence encoder via onnxruntime + tokenizers + huggingface_hub; downloads from HuggingFace).
spacy needs: pip install spacy, and the model wheel
https://github.com/explosion/spacy-models/releases/download/en_core_web_md-3.7.1/en_core_web_md-3.7.1-py3-none-any.whl
(pip install --no-deps on that file). The embeddings are cached in data/text/.

    python3 benchmark_embeddings.py                      # spaCy word vectors, 3 seeds
    python3 benchmark_embeddings.py --encoder minilm     # sentence encoder
"""
import argparse
import csv
import io
import os
import urllib.request
from collections import defaultdict

import numpy as np

from classifier import ColonyClassifier

BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "text")


def embedder(encoder):
    """Return a function texts -> array of embeddings."""
    if encoder == "spacy":
        import spacy
        nlp = spacy.load("en_core_web_md", disable=["parser", "ner", "tagger", "lemmatizer", "attribute_ruler"])
        return lambda texts: np.array([d.vector for d in nlp.pipe(texts, batch_size=256)])
    from huggingface_hub import hf_hub_download            # all-MiniLM-L6-v2, ONNX, mean pooled
    import onnxruntime as ort
    from tokenizers import Tokenizer
    repo = "sentence-transformers/all-MiniLM-L6-v2"
    tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
    tok.enable_truncation(max_length=128); tok.enable_padding()
    sess = ort.InferenceSession(hf_hub_download(repo, "onnx/model.onnx"), providers=["CPUExecutionProvider"])
    names = {i.name for i in sess.get_inputs()}

    def run(texts):
        out = []
        for i in range(0, len(texts), 128):
            enc = tok.encode_batch(texts[i:i + 128])
            ids = np.array([e.ids for e in enc], dtype=np.int64); mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            h = sess.run(None, {k: v for k, v in feed.items() if k in names})[0]
            out.append((h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True))
        return np.vstack(out)
    return run


def load(encoder="spacy"):
    os.makedirs(DATA, exist_ok=True)
    cache = os.path.join(DATA, "banking77_" + ("md" if encoder == "spacy" else encoder) + ".npz")
    if not os.path.exists(cache):
        emb = embedder(encoder)
        out = {}
        for split in ("train", "test"):
            raw = urllib.request.urlopen(BASE + split + ".csv", timeout=60).read().decode()
            rows = list(csv.DictReader(io.StringIO(raw)))
            out["X" + split] = emb([r["text"] for r in rows])
            out["y" + split] = np.array([r["category"] for r in rows])
        np.savez(cache, **out)
    z = np.load(cache)
    names = sorted(set(z["ytrain"]))
    ix = {n: i for i, n in enumerate(names)}
    unit = lambda X: X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    return (unit(z["Xtrain"]), np.array([ix[n] for n in z["ytrain"]]),
            unit(z["Xtest"]), np.array([ix[n] for n in z["ytest"]]))


def knn5(A, ya, Q, k=5):
    """k=5 nearest stored vectors (cosine, vectors are unit length), majority vote, chunked."""
    out = []
    for i in range(0, len(Q), 500):
        S = Q[i:i + 500] @ A.T
        top = np.argpartition(-S, k - 1, axis=1)[:, :k]
        votes = ya[top]
        out += [np.bincount(v, minlength=77).argmax() for v in votes]
    return np.array(out)


class SoftmaxMLP:
    def __init__(self, n_in, n_out, hidden=256, seed=0):
        r = np.random.default_rng(seed)
        self.W1 = r.normal(0, 1 / np.sqrt(n_in), (n_in, hidden)); self.b1 = np.zeros(hidden)
        self.W2 = r.normal(0, 1 / np.sqrt(hidden), (hidden, n_out)); self.b2 = np.zeros(n_out)
        self.r = r

    def logits(self, X):
        return np.maximum(X @ self.W1 + self.b1, 0) @ self.W2 + self.b2

    def fit(self, X, Y, epochs=30, lr=0.3, batch=64):
        for _ in range(epochs):
            order = self.r.permutation(len(X))
            for i in range(0, len(X), batch):
                j = order[i:i + batch]
                h = np.maximum(X[j] @ self.W1 + self.b1, 0)
                z = h @ self.W2 + self.b2
                p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
                p[np.arange(len(j)), Y[j]] -= 1; p /= len(j)
                gh = (p @ self.W2.T) * (h > 0)
                self.W2 -= lr * h.T @ p; self.b2 -= lr * p.sum(0)
                self.W1 -= lr * X[j].T @ gh; self.b1 -= lr * gh.sum(0)

    def predict(self, X, allowed):
        z = self.logits(X); mask = np.full(z.shape[1], -1e9); mask[allowed] = 0
        return (z + mask).argmax(1)


def split(Xtr, ytr, seed, n_val=0.15):
    r = np.random.default_rng(1000 + seed)
    idx = r.permutation(len(Xtr)); k = int(n_val * len(idx))
    return idx[k:], idx[:k]


def run(seed, Xtr, ytr, Xte, yte, cap, final=True, verbose=False):
    """cap: None or fraction of each task's sentences allowed as new cells. Returns dict method -> per-task accuracy."""
    r = np.random.default_rng(seed)
    classes = r.permutation(77)
    tasks = [classes[i:i + 11] for i in range(0, 77, 11)]
    fit_idx, val_idx = split(Xtr, ytr, seed)
    Xe, ye = (Xte, yte) if final else (Xtr[val_idx], ytr[val_idx])
    res = defaultdict(list)
    meta = {}
    cols = {cap_: ColonyClassifier(max_cells=9000, epochs=2, budget_frac=cap_) for cap_ in (cap,)}
    colony = cols[cap]
    mlp_ft, mlp_rp = SoftmaxMLP(Xtr.shape[1], 77, seed=seed), SoftmaxMLP(Xtr.shape[1], 77, seed=seed)
    buf_x, buf_y = [], []
    seen, store_x, store_y = [], [], []
    for t in tasks:
        m = fit_idx[np.isin(ytr[fit_idx], t)]
        X, y = Xtr[m], ytr[m]
        seen = list(seen) + list(t)
        colony.partial_fit(X, list(y))
        mlp_ft.fit(X, y)
        k = max(1, 200 // len(seen))                                 # class-balanced replay buffer of about 200 sentences
        keep = {c: [i for i, lab in enumerate(buf_y) if lab == c][:k] for c in set(buf_y)}
        buf_x = [buf_x[i] for c in keep for i in keep[c]]; buf_y = [buf_y[i] for c in keep for i in keep[c]]
        for c in t:
            ids = np.nonzero(y == c)[0][:k]
            buf_x += [X[i] for i in ids]; buf_y += [c] * len(ids)
        mlp_rp.fit(np.vstack([X] + ([np.array(buf_x)] if buf_x else [])), np.concatenate([y] + ([np.array(buf_y)] if buf_y else [])))
        store_x.append(X); store_y.append(y)
        s = np.isin(ye, seen)
        Xs, ys = Xe[s], ye[s]
        res["colony"].append(float(np.mean(np.array(colony.predict(Xs)) == ys)))
        res["kNN (all sentences stored)"].append(float(np.mean(knn5(np.vstack(store_x), np.concatenate(store_y), Xs) == ys)))
        res["MLP, fine-tuned only"].append(float(np.mean(mlp_ft.predict(Xs, seen) == ys)))
        res["MLP + replay of 200"].append(float(np.mean(mlp_rp.predict(Xs, seen) == ys)))
        if verbose:
            print(t, {k: round(v[-1], 3) for k, v in res.items()}, colony.memory()["cells"], flush=True)
    meta["cells"] = colony.memory()["cells"]; meta["raw"] = colony.memory()["raw_samples"]
    return res, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--encoder", default="spacy", help="spacy (word vectors) or minilm (sentence encoder)")
    a = ap.parse_args()
    Xtr, ytr, Xte, yte = load(a.encoder)
    print(f"{len(Xtr)} train / {len(Xte)} test sentences, 77 intents, {Xtr.shape[1]}-number embeddings ({a.encoder})\n")
    print("choosing the per-task cell cap on validation sentences (seed 0, test set not used):")
    scores = {}
    for cap in (None, 0.5, 0.25):
        res, meta = run(0, Xtr, ytr, Xte, yte, cap, final=False)
        scores[cap] = np.mean(res["colony"]); print(f"  cap {cap}: validation average {scores[cap]:.3f}, {meta['cells']} cells", flush=True)
    best = max(scores, key=scores.get); print(f"-> cap {best}\n")
    allres, cells, raws = defaultdict(list), [], []
    for seed in range(a.seeds):
        res, meta = run(seed, Xtr, ytr, Xte, yte, best, final=True)
        for k, v in res.items(): allres[k].append(v)
        cells.append(meta["cells"]); raws.append(meta["raw"])
    print("TEST accuracy on all intents seen so far, after tasks 1..7 (mean over seeds); average over tasks; after the last task; first-task intents are not split out")
    for k, v in allres.items():
        v = np.array(v); m = v.mean(0)
        print(f"{k:30}" + " ".join(f"{x:.3f}" for x in m) + f"   avg {m.mean():.3f}  final {m[-1]:.3f} (+-{v[:, -1].std():.3f})")
    print(f"colony memory at the end: {int(np.mean(cells))} cells + {int(np.mean(raws))} raw sentences' vectors (kNN: {len(Xtr) * 85 // 100} stored)")
