"""B.1.3 - POS tagging with roberta-base (frozen), static vectors and counts. No training.

Run `python roberta_encode.py vectors` and `python roberta_encode.py masks` first (they fill data/roberta).
"""
import os
from collections import Counter

import numpy as np
import torch

from b1_1 import HERE, START, evaluate, read_tagged, read_words
from b1_2 import K, VectorTagger
from roberta_encode import CACHE, tok, train_sample


def load(name):
    return torch.from_numpy(np.load(os.path.join(CACHE, name + ".npy")).astype(np.float32))


def neighbors(kind, zscore, sets, sent_id):
    """K most similar train words in context. Train queries may not use their own sentence."""
    T = load("train_" + kind)
    mu, sd = (T.mean(0), T.std(0)) if zscore else (0.0, 1.0)
    T = torch.nn.functional.normalize((T - mu) / sd, dim=1)
    out = {}
    for name, sel in sets.items():
        Q = T[sel] if name == "train" else torch.nn.functional.normalize((load(f"{name}_{kind}") - mu) / sd, dim=1)
        idx = []
        for a in range(0, len(Q), 500):
            S = Q[a:a + 500] @ T.T
            if name == "train":
                for r in range(len(S)):
                    lo, hi = sent_id[sel[a + r]]
                    S[r, lo:hi] = -9
            idx.append(S.topk(K).indices)
        out[name] = torch.cat(idx).numpy()
        print("neighbors", kind, zscore, name, len(Q), flush=True)
    return out


class RobertaTagger(VectorTagger):
    """viterbi(ws) is called on sentences of a split; self.pos is the offset of the sentence in it"""
    use_masks = False

    def votes(self, i):
        c = Counter(self.gold[self.nn[self.pos + i]].tolist())
        return {t: c.get(x, 0) for x, t in enumerate(self.tags)}, len(c)

    def mixed(self, ws, padded, i):
        # the counts estimate is the fallback of the roberta neighbors (Witten-Bell, as everywhere)
        self.use_context = False
        base = super().local(ws, padded, i, True)
        z = sum(base.values())
        v, k = self.votes(i)
        d = {t: (v[t] + k * base[t] / z) / (K + k) for t in self.tags}
        if self.use_masks:
            c = Counter()
            for j, p in zip(self.mask_ids[self.pos + i], self.mask_p[self.pos + i]):
                w = self.piece(j)
                if w in self.word.c:
                    n = self.word.n[w]
                    for t, x in self.word.c[w].items():
                        c[t] += K * float(p) * x / n
            n, k = sum(c.values()), len(c)
            if n:
                d = {t: d[t] * (c[t] + k * self.uni[t]) / (n + k) / self.uni[t] for t in d}
        return d

    _pieces = {}

    def piece(self, j):
        if j not in self._pieces:
            self._pieces[j] = tok.decode([j]).strip()
        return self._pieces[j]

    def local(self, ws, padded, i, neighbors):
        return self.mixed(ws, padded, i)

    # ---- the steps ----
    def knn_only(self, ws):
        out = []
        for i in range(len(ws)):
            v, _ = self.votes(i)
            out.append(max(v, key=v.get))
        return out

    def no_viterbi(self, ws):
        padded = [START] + ws + [START]
        out = []
        for i in range(len(ws)):
            d = self.mixed(ws, padded, i)
            out.append(max(d, key=d.get))
        return out


if __name__ == "__main__":
    train, dev, test = read_tagged("train"), read_tagged("dev"), read_words("test-input")
    off = np.concatenate([[0], np.cumsum([len(s) for s in train])])
    sample = train_sample()
    sel = np.concatenate([np.arange(off[i], off[i + 1]) for i in sample])
    own = {p: (off[i], off[i + 1]) for i in sample for p in range(off[i], off[i + 1])}
    sets = {"dev": None, "test": None, "train": sel}
    NN = {("last", False): None, ("last", True): None, ("mean", True): None}
    for key in NN:
        f = os.path.join(CACHE, "nn_%s_%d.npz" % key)
        if not os.path.exists(f):
            np.savez(f, **neighbors(*key, sets, own))
        NN[key] = dict(np.load(f))
    M = {n: np.load(os.path.join(CACHE, f + "_masks.npz")) for n, f in
         (("dev", "dev"), ("test", "test"), ("train", "trainsample"))}
    M = {n: (m["ids"], m["p"]) for n, m in M.items()}

    tg = RobertaTagger(train, [w for s in dev for w, _ in s] + [w for s in test for w in s])

    def run(split, sents, key, method, masks):
        """tags all sentences of a split with one method"""
        tg.nn, (tg.mask_ids, tg.mask_p), tg.use_masks, tg.pos = NN[key][split], M[split], masks, 0
        out = []
        for ws in sents:
            out.append(method(ws))
            tg.pos += len(ws)
        return out

    vit = lambda ws: tg.viterbi(ws, neighbors=True)
    steps = [("1 neighbors, last layer, raw", ("last", False), tg.knn_only, False),
             ("2 neighbors, last layer, standardized", ("last", True), tg.knn_only, False),
             ("3 neighbors, mean of layers, stand.", ("mean", True), tg.knn_only, False),
             ("4 = 3 + B.1.2 counts", ("mean", True), tg.no_viterbi, False),
             ("5 = 4 + Viterbi", ("mean", True), vit, False),
             ("6 = 4 + mask substitutes", ("mean", True), tg.no_viterbi, True),
             ("7 = 5 + mask substitutes", ("mean", True), vit, True)]
    dev_w = [[w for w, _ in s] for s in dev]
    tr_g = [train[i] for i in sample]
    tr_w = [[w for w, _ in s] for s in tr_g]
    results = {}
    for name, key, method, masks in steps:
        scores = []
        for split, gold, words in (("dev", dev, dev_w), ("train", tr_g, tr_w)):
            it = iter(run(split, words, key, method, masks))
            scores.append(evaluate(gold, lambda ws: next(it), tg.word.c))
        results[name] = scores[0][0]
        print("DEV acc=%.2f known=%.2f unknown=%.2f | TRAIN acc=%.2f | %s" % (scores[0] + (scores[1][0], name)), flush=True)
        preds = run("test", test, key, method, masks)
        with open(os.path.join(CACHE, "test_step" + name[0] + ".txt"), "w", encoding="utf-8") as f:
            for ws, ts in zip(test, preds):
                f.write(" ".join(f"{w}/{t}" for w, t in zip(ws, ts)) + "\n")
