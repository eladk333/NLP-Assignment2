"""B.1.2 - POS tagging with static vectors + the counts of B.1.1 (no training).

Usage: python b1_2.py            -> dev scores, writes POS_preds_B-1-2.txt
       python b1_2.py --train    -> also scores 1500 random train sentences
       python b1_2.py --window   -> also scores the vectors-only window method (slow)
"""
import os
import random
import re
import sys
from collections import Counter, defaultdict

import gensim.downloader as dl
import numpy as np

from b1_1 import CountTagger, HERE, START, evaluate, read_tagged, read_words

K = 10                                   # number of neighbors, fixed in advance
WINDOW = [(-2, .5), (-1, 1.), (1, 1.), (2, .5)]   # context position, weight 1/distance


def variants(w):
    yield w
    yield re.sub(r"\d", "#", w)          # google-news vectors replace digits by '#'
    yield w.lower()
    yield w.capitalize()


def lookup(model, w):
    for v in variants(w):
        if v in model.key_to_index:
            return model[v]
    if any(ch.isdigit() for ch in w) and "1" in model.key_to_index:
        return model["1"]                # glove: unseen numbers behave like a number
    return None


def normed(model, words):
    M = np.zeros((len(words), model.vector_size), dtype=np.float32)
    for i, w in enumerate(words):
        v = lookup(model, w)
        if v is not None:
            M[i] = v / np.linalg.norm(v)
    return M


class VectorTagger(CountTagger):
    def __init__(self, train, other_words):
        super().__init__(train)
        self.known = sorted(self.word.c)
        self.vocab = self.known + sorted(set(other_words) - set(self.known)) + [START]
        self.id = {w: i for i, w in enumerate(self.vocab)}
        w2v = dl.load("word2vec-google-news-300")
        W = normed(w2v, self.vocab)
        del w2v
        glove = dl.load("glove-wiki-gigaword-200")
        self.G = normed(glove, self.vocab)
        del glove
        # K nearest train words (word2vec) of every word, never the word itself
        self.near = {}
        n, has = len(self.known), np.linalg.norm(W, axis=1) > 0
        for a in range(0, len(self.vocab), 1000):
            S = W[a:a + 1000] @ W[:n].T
            for r in range(len(S)):
                i = a + r
                if not has[i]:
                    continue
                if i < n:
                    S[r, i] = -1
                top = np.argpartition(-S[r], K)[:K]
                self.near[self.vocab[i]] = [(self.known[j], float(S[r, j])) for j in top if S[r, j] > 0]
        # all occurrences of every train word: ids of the surrounding words + tag
        self.tags = sorted(self.uni)
        tid = {t: i for i, t in enumerate(self.tags)}
        self.ctx, self.tok, self.gold = [], [], []
        occ = defaultdict(list)
        for s in train:
            ids = [self.id[w] for w, _ in s]
            for i, (w, t) in enumerate(s):
                occ[w].append(len(self.tok))
                self.tok.append(ids[i])
                self.gold.append(tid[t])
                self.ctx.append(self.context(ids, i))
        self.ctx, self.tok, self.gold = np.array(self.ctx), np.array(self.tok), np.array(self.gold)
        self.occ = {w: np.array(o) for w, o in occ.items()}
        self._rows, self.use_context, self.use_unknown = {}, True, True
        self._vlex = {}

    def context(self, ids, i):
        st = self.id[START]
        return [ids[i + d] if 0 <= i + d < len(ids) else st for d, _ in WINDOW]

    def row(self, j):                    # glove similarity of word j to the whole vocabulary
        if j not in self._rows:
            if len(self._rows) > 12000:
                self._rows.clear()
            r = self.G @ self.G[j]
            r[j] = 1.0                   # identical word (also when it has no vector)
            self._rows[j] = r
        return self._rows[j]

    # P(tag | similar words), each neighbor votes with its own tag distribution
    def neighbor_table(self, w):
        votes = Counter()
        for v, sim in self.near.get(w, []):
            n = self.word.n[v]
            for t, c in self.word.c[v].items():
                votes[t] += sim * c / n
        return votes

    def lexical(self, w, first):
        if not self.use_unknown:
            return super().lexical(w, first)
        key = (w, first)
        if key not in self._vlex:
            d = self.uni
            for ctx in self.suffix_contexts(w, first):
                d = self.suf.smooth(ctx, d)
            if first and w not in self.word.c and w.lower() in self.word.c:
                d = self.word.smooth(w.lower(), d)
            votes = self.neighbor_table(w)
            if votes:                    # combine spelling and neighbors as independent evidence
                n, k = sum(votes.values()), len(votes)
                q = {t: (votes[t] + k * p) / (n + k) for t, p in self.uni.items()}
                d = {t: d[t] * q[t] / self.uni[t] for t in d}
                z = sum(d.values())
                d = {t: p / z for t, p in d.items()}
            self._vlex[key] = self.word.smooth(w, d)
        return self._vlex[key]

    def local(self, ws, padded, i, neighbors):
        w = ws[i]
        if not self.use_context or len(self.word.c.get(w, ())) < 2:
            return super().local(ws, padded, i, neighbors)
        lex = self.lexical(w, i == 0)
        cx = self.context([self.id[x] for x in ws], i)
        left, right = self.context_votes(w, cx, (0, 1), lex), self.context_votes(w, cx, (2, 3), lex)
        if self.use_context == "override":      # similar contexts on top of the exact counts
            base = super().local(ws, padded, i, neighbors)
            return {t: base[t] * left[t] * right[t] / lex[t] ** 2 for t in lex}
        # similar contexts only as the fallback of the exact previous / next word counts
        a = self.prev_w.smooth((padded[i], w), left)
        b = self.next_w.smooth((w, padded[i + 2]), right)
        return {t: a[t] * b[t] / lex[t] for t in lex}

    def context_votes(self, w, cx, slots, lex):
        """the K train occurrences of w whose left (or right) context is most similar vote for a tag"""
        o = self.occ[w]
        sim = np.zeros(len(o), dtype=np.float32)
        for c in slots:
            sim += WINDOW[c][1] * self.row(cx[c])[self.ctx[o, c]]
        if len(o) > K:
            o = o[np.argpartition(-sim, K)[:K]]
        votes = Counter(self.gold[o].tolist())
        n, k = len(o), len(votes)
        return {t: (votes.get(x, 0) + k * lex[t]) / (n + k) for x, t in enumerate(self.tags)}

    # ---- vectors only, no Viterbi: nearest train positions by (prev, word, next) vectors ----
    def window_only(self, ws):
        ids, out = [self.id[w] for w in ws], []
        for i in range(len(ids)):
            c = self.context(ids, i)
            sim = 2 * self.row(ids[i])[self.tok] + self.row(c[1])[self.ctx[:, 1]] + self.row(c[2])[self.ctx[:, 2]]
            top = np.argpartition(-sim, K)[:K]
            out.append(self.tags[Counter(self.gold[top].tolist()).most_common(1)[0][0]])
        return out


if __name__ == "__main__":
    train, dev, test = read_tagged("train"), read_tagged("dev"), read_words("test-input")
    tg = VectorTagger(train, [w for s in dev for w, _ in s] + [w for s in test for w in s])
    vocab = tg.word.c

    def step(unknown, context):
        def f(ws):
            tg.use_unknown, tg.use_context = unknown, context
            return tg.viterbi(ws, neighbors=True)
        return f

    steps = [("0 B.1.1 counts only", step(False, False)),
             ("1 + similar words (word2vec)", step(True, False)),
             ("2 + similar contexts on top", step(True, "override")),
             ("3 + similar contexts as fallback", step(True, "fallback"))]
    for name, f in steps:
        print("DEV   %-36s acc=%.2f known=%.2f unknown=%.2f" % ((name,) + evaluate(dev, f, vocab)), flush=True)
    final = steps[1][1]                  # the version we submit
    with open(os.path.join(HERE, "POS_preds_B-1-2.txt"), "w", encoding="utf-8") as f:
        for ws in test:
            f.write(" ".join(f"{w}/{t}" for w, t in zip(ws, final(ws))) + "\n")
    if "--train" in sys.argv:
        sample = random.Random(0).sample(train, 1500)
        for name, f in steps:
            print("TRAIN %-36s acc=%.2f" % (name, evaluate(sample, f, vocab)[0]), flush=True)
    if "--window" in sys.argv:
        print("DEV   %-36s acc=%.2f known=%.2f unknown=%.2f" % (("vectors only (window)",) + evaluate(dev, tg.window_only, vocab)), flush=True)
