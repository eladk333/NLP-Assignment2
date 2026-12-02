"""B.1.1 - POS tagging using only counts (no vectors, no training by optimization).

Usage: python b1_1.py          -> dev scores of all steps, writes POS_preds_B-1-1.txt
       python b1_1.py --train  -> also scores the train set
"""
import math
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "data-pos", "ass2-tagger-")
START = "<s>"
RARE = 10      # words seen at most this often are used to learn about unknown words (as in the TnT tagger)
MAX_SUF = 5


def read_tagged(name):
    with open(DATA + name, encoding="utf-8") as f:
        return [[tuple(x.rsplit("/", 1)) for x in line.split()] for line in f]


def read_words(name):
    with open(DATA + name, encoding="utf-8") as f:
        return [line.split() for line in f]


class Table:
    """Counts of tags per context. Smoothing is Witten-Bell: the weight given to the more general
    estimate is (#different tags seen in this context), so it comes from the counts themselves."""

    def __init__(self):
        self.c = defaultdict(Counter)
        self.n = Counter()

    def add(self, ctx, tag, k=1):
        self.c[ctx][tag] += k
        self.n[ctx] += k

    def smooth(self, ctx, backoff):
        seen = self.c.get(ctx)
        if not seen:
            return backoff
        n, k = self.n[ctx], len(seen)
        return {t: (seen.get(t, 0) + k * p) / (n + k) for t, p in backoff.items()}


def shape(word, first):
    if re.fullmatch(r"[\d.,:/\\-]*\d[\d.,:/\\-]*", word):
        return "number"
    s = "digit" if any(ch.isdigit() for ch in word) else ""
    if word[0].isupper():
        s += "ALLCAPS" if word.isupper() and len(word) > 1 else "Cap"
        s += "-first" if first else ""
    if "-" in word:
        s += "-hyphen"
    return s or "lower"


class CountTagger:
    def __init__(self, train):
        self.word, self.suf = Table(), Table()
        self.prev_w, self.next_w = Table(), Table()
        self.tri, self.bi = Table(), Table()
        freq = Counter(w for s in train for w, _ in s)
        tags = Counter(t for s in train for _, t in s)
        total = sum(tags.values())
        self.uni = {t: c / total for t, c in tags.items()}
        self.log_uni = {t: math.log(p) for t, p in self.uni.items()}
        self.top = {}
        for s in train:
            ws = [START] + [w for w, _ in s] + [START]
            t2, t1 = START, START
            for i, (w, t) in enumerate(s):
                self.word.add(w, t)
                self.prev_w.add((ws[i], w), t)
                self.next_w.add((w, ws[i + 2]), t)
                self.tri.add((t2, t1), t)
                self.bi.add(t1, t)
                if freq[w] <= RARE:
                    for ctx in self.suffix_contexts(w, i == 0):
                        self.suf.add(ctx, t)
                t2, t1 = t1, t
        self.top = {w: c.most_common(1)[0][0] for w, c in self.word.c.items()}
        self._trans, self._lex = {}, {}

    @staticmethod
    def suffix_contexts(w, first):
        sh, lw = shape(w, first), w.lower()
        return [(sh,)] + [(sh, lw[-k:]) for k in range(1, min(MAX_SUF, len(lw)) + 1)]

    # P(tag | word), from the word itself backed off to its ending and shape
    def lexical(self, w, first):
        key = (w, first)
        if key not in self._lex:
            d = self.uni
            for ctx in self.suffix_contexts(w, first):
                d = self.suf.smooth(ctx, d)
            if first and w not in self.word.c and w.lower() in self.word.c:
                d = self.word.smooth(w.lower(), d)
            self._lex[key] = self.word.smooth(w, d)
        return self._lex[key]

    def transition(self, t2, t1):
        key = (t2, t1)
        if key not in self._trans:
            d = self.tri.smooth(key, self.bi.smooth(t1, self.uni))
            self._trans[key] = {t: math.log(p) for t, p in d.items()}
        return self._trans[key]

    # ---- the steps ----
    def baseline(self, ws):
        return [self.top.get(w, "NN") for w in ws]

    def unigram(self, ws):
        out = []
        for i, w in enumerate(ws):
            d = self.lexical(w, i == 0)
            out.append(max(d, key=d.get))
        return out

    def local(self, ws, padded, i, neighbors):
        w = ws[i]
        lex = self.lexical(w, i == 0)
        if neighbors:   # also use the actual previous / next word
            a = self.prev_w.smooth((padded[i], w), lex)
            b = self.next_w.smooth((w, padded[i + 2]), lex)
            lex = {t: a[t] * b[t] / lex[t] for t in lex}
        return lex

    def viterbi(self, ws, neighbors=False, beam=40):
        padded = [START] + ws + [START]
        states = {(START, START): (0.0, None)}
        back = []
        for i, w in enumerate(ws):
            lex = self.local(ws, padded, i, neighbors)
            m = max(lex.values())
            # P(word|tag) is proportional to P(tag|word)/P(tag)
            cand = [(t, math.log(p) - self.log_uni[t]) for t, p in lex.items() if p > m * 1e-5]
            new = {}
            for (t2, t1), (score, _) in states.items():
                tr = self.transition(t2, t1)
                for t, e in cand:
                    s = score + tr[t] + e
                    if (t1, t) not in new or s > new[(t1, t)][0]:
                        new[(t1, t)] = (s, (t2, t1))
            if len(new) > beam:
                new = dict(sorted(new.items(), key=lambda kv: -kv[1][0])[:beam])
            back.append(new)
            states = new
        state = max(states, key=lambda k: states[k][0])
        out = []
        for layer in reversed(back):
            out.append(state[1])
            state = layer[state][1]
        return out[::-1]


def evaluate(gold, predict, vocab):
    ok = n = ok_u = n_u = 0
    for s in gold:
        for (w, t), p in zip(s, predict([w for w, _ in s])):
            n += 1
            ok += t == p
            if w not in vocab:
                n_u += 1
                ok_u += t == p
    return 100 * ok / n, 100 * (ok - ok_u) / (n - n_u), 100 * ok_u / n_u if n_u else float("nan")


if __name__ == "__main__":
    train, dev = read_tagged("train"), read_tagged("dev")
    tg = CountTagger(train)
    steps = [("1 most frequent tag, unknown=NN", tg.baseline),
             ("2 + endings/shape for unknown words", tg.unigram),
             ("3 + previous two tags (Viterbi)", tg.viterbi),
             ("4 + previous and next word", lambda ws: tg.viterbi(ws, neighbors=True))]
    vocab = tg.word.c
    train_sents = {" ".join(w for w, _ in s) for s in train}
    dev_clean = [s for s in dev if " ".join(w for w, _ in s) not in train_sents]
    for name, f in steps:
        a, k, u = evaluate(dev, f, vocab)
        c = evaluate(dev_clean, f, vocab)[0]
        print(f"DEV   {name:38s} acc={a:.2f} known={k:.2f} unknown={u:.2f} | without train duplicates={c:.2f}", flush=True)
    test = read_words("test-input")
    with open(os.path.join(HERE, "POS_preds_B-1-1.txt"), "w", encoding="utf-8") as f:
        for ws in test:
            f.write(" ".join(f"{w}/{t}" for w, t in zip(ws, tg.viterbi(ws, neighbors=True))) + "\n")
    if "--train" in sys.argv:
        for name, f in steps:
            print(f"TRAIN {name:38s} acc={evaluate(train, f, vocab)[0]:.2f}", flush=True)
