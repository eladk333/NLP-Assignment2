"""B.2 - NER with frozen roberta-base neighbors + counts + word2vec + Viterbi. No training.
Run b2_encode.py first. Usage: python b2_ner.py   -> dev scores of all versions, writes NER_preds.txt with FINAL"""
import math
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict

import numpy as np
import torch

from b1_2 import K, VectorTagger
from b1_1 import START
from b2_encode import CACHE, DATA, HERE, documents, read_tagged, read_words


def load(name):
    return torch.from_numpy(np.load(os.path.join(CACHE, name + ".npy")).astype(np.float32))


def neighbors(key, std, words, train_words, train_doc, sel):
    """for every word: the K most similar train words (any word), and the K most similar occurrences of
    the same word (-1 = none). Train queries never use their own document."""
    f = os.path.join(CACHE, "nn_%s_%d.npz" % (key, std))
    if os.path.exists(f):
        return dict(np.load(f))
    T = load("train_" + key)
    mu, sd = (T.mean(0), T.std(0)) if std else (0., 1.)
    T = torch.nn.functional.normalize((T - mu) / sd, dim=1)
    occ = defaultdict(list)
    for j, w in enumerate(train_words):
        occ[w].append(j)
    occ = {w: torch.tensor(o) for w, o in occ.items()}
    out = {}
    for name, ws in words.items():
        Q = T[sel] if name == "train" else torch.nn.functional.normalize((load(f"{name}_{key}") - mu) / sd, dim=1)
        any_, same = np.zeros((len(ws), K), np.int64), np.full((len(ws), K), -1, np.int64)
        for a in range(0, len(ws), 500):
            S = Q[a:a + 500] @ T.T
            for r in range(len(S)):
                if name == "train":
                    S[r, train_doc == train_doc[sel[a + r]]] = -9
                o = occ.get(ws[a + r])
                if o is not None:
                    top = S[r, o].topk(min(K, len(o)))
                    ids = o[top.indices][top.values > -5].numpy()
                    same[a + r, :len(ids)] = ids
            any_[a:a + 500] = S.topk(K).indices.numpy()
        out[name + "_any"], out[name + "_same"] = any_, same
        print("neighbors", key, std, name, flush=True)
    np.savez(f, **out)
    return out


class NerTagger(VectorTagger):
    cfg = {}

    def transition(self, t2, t1):
        key = (t2, t1)
        if key not in self._trans:              # I-X can only continue a span of type X
            d = super().transition(t2, t1)
            self._trans[key] = {t: (-1e9 if t[0] == "I" and t1[1:] != t[1:] else p) for t, p in d.items()}
        return self._trans[key]

    @staticmethod
    def wb(votes, backoff):
        n, k = sum(votes.values()), len(votes)
        return {t: (votes.get(t, 0) + k * p) / (n + k) for t, p in backoff.items()} if n else backoff

    @staticmethod
    def norm(d):
        z = sum(d.values())
        return {t: p / z for t, p in d.items()}

    def estimate(self, ws, padded, i, pos):
        """P(tag | everything we know about this word)"""
        c, w = self.cfg, ws[i]
        lex = self.lexical(w, i == 0)
        d = lex if c["lex"] else self.uni
        if c["any"]:
            q = self.wb(Counter(self.tags[x] for x in self.gold[self.nn["any"][pos]]), self.uni)
            d = self.norm({t: d[t] * q[t] / self.uni[t] for t in d})
        if c["same"]:
            ids = self.nn["same"][pos]
            d = self.wb(Counter(self.tags[x] for x in self.gold[ids[ids >= 0]]), d)
        if c["counts"]:
            a = self.prev_w.smooth((padded[i], w), lex)
            b = self.next_w.smooth((w, padded[i + 2]), lex)
            d = self.norm({t: d[t] * a[t] * b[t] / lex[t] ** 2 for t in d})
        return d

    def predict(self, sents):
        self.use_context = False
        ests, pos = [], 0
        for ws in sents:
            padded = [START] + ws + [START]
            ests.append([self.estimate(ws, padded, i, pos + i) for i in range(len(ws))])
            pos += len(ws)
        if self.cfg["doc"]:
            self.share(sents, ests)
        out = []
        for ws, e in zip(sents, ests):
            if self.cfg["viterbi"]:
                self.cur = e
                out.append(self.viterbi(ws))
            else:
                out.append([max(d, key=d.get) for d in e])
        return out

    def local(self, ws, padded, i, neighbors):
        return self.cur[i]

    def share(self, sents, ests):
        """the same capitalized word in one document should usually have the same type: average the type
        probabilities over its occurrences and take the mean of that and the word's own probabilities"""
        typ = lambda t: t[2:] or "O"
        doc, groups = documents(sents), defaultdict(list)
        for s, ws in enumerate(sents):
            for i, w in enumerate(ws):
                if w[0].isupper():
                    groups[(doc[s], w)].append((s, i))
        for occ in groups.values():
            if len(occ) < 2:
                continue
            mass = []
            for s, i in occ:
                m = Counter()
                for t, p in ests[s][i].items():
                    m[typ(t)] += p
                mass.append(m)
            avg = {y: sum(m[y] for m in mass) / len(mass) for y in mass[0]}
            for (s, i), m in zip(occ, mass):
                ests[s][i] = {t: p * (m[typ(t)] + avg[typ(t)]) / 2 / m[typ(t)] for t, p in ests[s][i].items()}


def spans(tags):
    out, cur, prev = set(), None, "O"
    for i, t in enumerate(list(tags) + ["O"]):
        start = t[0] == "B" or (t[0] == "I" and (prev == "O" or prev[2:] != t[2:]))
        if cur and (start or t == "O"):
            out.add((cur[0], i, cur[1]))
            cur = None
        if start:
            cur = (i, t[2:])
        prev = t
    return out


def prf(gold, pred):
    G = {(s,) + x for s, g in enumerate(gold) for x in spans(g)}
    P = {(s,) + x for s, p in enumerate(pred) for x in spans(p)}
    c = len(G & P)
    p, r = c / max(len(P), 1), c / len(G)
    return 100 * p, 100 * r, 100 * 2 * p * r / max(p + r, 1e-9)


def write(path, sents, pred):
    """back to the format of the data: I-X, and B-X only right after another span of the same type"""
    with open(path, "w", encoding="utf-8") as f:
        for ws, ts in zip(sents, pred):
            out, prev = [], "O"
            for w, t in zip(ws, ts):
                u = "I" + t[1:] if t[0] == "B" and not (prev != "O" and prev[2:] == t[2:]) else t
                out.append(f"{w}/{u}")
                prev = t
            f.write(" ".join(out) + "\n")


def cfg(**k):
    return dict(dict(lex=0, any=0, same=0, counts=0, viterbi=0, doc=0), **k)


C = dict(lex=1, counts=1, viterbi=1)
VERSIONS = [  # name, vectors, standardize, config
    ("01 words+spelling+word2vec", None, 0, cfg(lex=1)),
    ("02 01 + counts + viterbi", None, 0, cfg(**C)),
    ("03 02 + doc sharing", None, 0, cfg(**C, doc=1)),
    ("04 any, sent last", "sent_last", 0, cfg(any=1)),
    ("05 any, sent mean std", "sent_mean", 1, cfg(any=1)),
    ("06 any, doc last", "doc_last", 0, cfg(any=1)),
    ("07 any, doc last std", "doc_last", 1, cfg(any=1)),
    ("08 any, doc mean std", "doc_mean", 1, cfg(any=1)),
    ("09 any+viterbi, doc last", "doc_last", 0, cfg(any=1, viterbi=1)),
    ("10 any+viterbi, doc mean std", "doc_mean", 1, cfg(any=1, viterbi=1)),
    ("11 any+lex+vit, doc mean std", "doc_mean", 1, cfg(any=1, lex=1, viterbi=1)),
    ("12 any+lex+counts+vit, sent mean std", "sent_mean", 1, cfg(any=1, **C)),
    ("13 any+lex+counts+vit, doc mean std", "doc_mean", 1, cfg(any=1, **C)),
    ("14 any+lex+counts+vit, doc last", "doc_last", 0, cfg(any=1, **C)),
    ("15 13 + same", "doc_mean", 1, cfg(any=1, same=1, **C)),
    ("16 11 + same", "doc_mean", 1, cfg(any=1, same=1, lex=1, viterbi=1)),
    ("17 13 + doc sharing", "doc_mean", 1, cfg(any=1, doc=1, **C)),
    ("18 15 + doc sharing", "doc_mean", 1, cfg(any=1, same=1, doc=1, **C)),
    ("19 11 + doc sharing", "doc_mean", 1, cfg(any=1, lex=1, viterbi=1, doc=1)),
    ("20 16 + doc sharing", "doc_mean", 1, cfg(any=1, same=1, lex=1, viterbi=1, doc=1)),
    ("21 10 + doc sharing", "doc_mean", 1, cfg(any=1, viterbi=1, doc=1)),
]

if __name__ == "__main__":
    train, dev, test = read_tagged("train"), read_tagged("dev"), read_words("test.blind")
    tw = [[w for w, _ in s] for s in train]
    d = documents(tw)
    train_doc = np.array([d[s] for s, ws in enumerate(tw) for _ in ws])
    pick = set(random.Random(0).sample(range(max(d) + 1), 150))      # train score: 150 whole documents
    sample = [s for s in range(len(train)) if d[s] in pick]
    sel = np.where(np.isin(train_doc, list(pick)))[0]
    S = {"dev": [[w for w, _ in s] for s in dev], "test": test, "train": [tw[s] for s in sample]}
    gold = {"dev": [[t for _, t in s] for s in dev], "train": [[t for _, t in train[s]] for s in sample]}
    flat = {n: [w for s in v for w in s] for n, v in S.items()}
    train_doc = torch.tensor(train_doc)
    tg = NerTagger(train, flat["dev"] + flat["test"])
    allw = [w for s in tw for w in s]
    NN = {}

    def run(split, v):
        _, key, std, tg.cfg = v
        if key:
            if (key, std) not in NN:
                NN[key, std] = neighbors(key, std, flat, allw, train_doc, sel)
            tg.nn = {k: NN[key, std][f"{split}_{k}"] for k in ("any", "same")}
        return tg.predict(S[split])

    want = sys.argv[1:]
    for v in VERSIONS:
        if want and v[0].split()[0] not in want:
            continue
        print("%-38s DEV P=%.2f R=%.2f F1=%.2f" % ((v[0],) + prf(gold["dev"], run("dev", v))),
              "| TRAIN P=%.2f R=%.2f F1=%.2f" % prf(gold["train"], run("train", v)), flush=True)
    if len(want) == 1:                       # one version: write its predictions
        v = [v for v in VERSIONS if v[0].startswith(want[0])][0]
        write(os.path.join(HERE, "NER_preds.txt"), test, run("test", v))
        f = os.path.join(CACHE, "dev_pred")
        write(f, S["dev"], run("dev", v))
        subprocess.run([sys.executable, os.path.join(HERE, "..", "assignemnt", "ner_eval.py"), os.path.join(DATA, "dev"), f])
