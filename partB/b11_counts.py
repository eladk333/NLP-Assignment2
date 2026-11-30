"""B.1.1 POS tagging with counts only (no vectors).
1) baseline: most frequent tag per word, unknown words -> tag guessed from suffix/shape counts.
2) trigram HMM Viterbi: P(t_i|t_{i-2},t_{i-1}) * P(w_i|t_i), all probabilities are relative frequencies.
Usage: python b11_counts.py  -> prints dev accuracies, writes POS_preds_B-1-1.txt"""
import math, os
from collections import Counter, defaultdict
from pos_common import TRAIN, DEV, TEST_IN, read_tagged, read_input, write_tagged, accuracy

train = read_tagged(TRAIN)
word_tag = defaultdict(Counter)
tag_count, trans, trans3 = Counter(), defaultdict(Counter), defaultdict(Counter)
for ws, ts in train:
    for w, t in zip(ws, ts):
        word_tag[w][t] += 1
        tag_count[t] += 1
    padded = ["<s>", "<s>"] + ts + ["</s>"]
    for a, b, c in zip(padded, padded[1:], padded[2:]):
        trans[b][c] += 1
        trans3[a, b][c] += 1
TAGS = sorted(tag_count)
N = sum(tag_count.values())


def shape(w, first=False):
    if any(c.isdigit() for c in w): return "num"
    if first and w[0].isupper() and not w.isupper(): return "cap-first"  # sentence-initial: capital says little
    if "-" in w: return "hyph-cap" if w[0].isupper() else "hyph"
    if w.isupper(): return "allcap"
    if w[0].isupper(): return "cap"
    return "low"


def sigs(w, first=False):
    """Backoff chain of signatures for an unknown word: shape + longest suffix first."""
    lw, sh = w.lower(), shape(w, first)
    return [(sh, lw[-k:]) for k in (4, 3, 2, 1) if len(lw) > k] + [(sh, "")]


# P(tag | signature) estimated from rare training words (they behave most like unseen words)
sig_tag = defaultdict(Counter)
rare = {w for w, c in word_tag.items() if sum(c.values()) <= 2}
for ws, ts in train:
    for i, (w, t) in enumerate(zip(ws, ts)):
        if w in rare:
            for s in sigs(w, i == 0):
                sig_tag[s][t] += 1


def unk_dist(w, first=False):
    for s in sigs(w, first):  # ponytail: plain backoff to the longest seen suffix, TnT-style interpolation if needed
        if sum(sig_tag[s].values()) >= 5:
            c = sig_tag[s]; tot = sum(c.values())
            return {t: n / tot for t, n in c.items()}
    return {"NN": 1.0}


def lookup(w):
    """word -> its counts in train, trying lowercase for sentence-initial capitals."""
    return word_tag.get(w) or word_tag.get(w.lower())


def baseline(ws):
    return [lookup(w).most_common(1)[0][0] if lookup(w) else max(unk_dist(w, i == 0).items(), key=lambda x: x[1])[0]
            for i, w in enumerate(ws)]


def log_emit(w, first=False):
    """log P(w|t) for every tag t that w can take."""
    c = lookup(w)
    if c and sum(c.values()) > 2:
        return {t: math.log(n / tag_count[t]) for t, n in c.items()}
    if c:  # rare word: its few observed tags may miss the right one, so add one pseudo-count from the suffix model
        n = sum(c.values()); u = unk_dist(w, first)
        return {t: math.log((c[t] + u.get(t, 0)) / (n + 1) / (tag_count[t] / N)) for t in set(c) | set(u)}
    # unknown: P(w|t) ∝ P(t|sig) / P(t)  (Bayes; the P(w) factor is the same for all tags)
    return {t: math.log(p / (tag_count[t] / N)) for t, p in unk_dist(w, first).items()}


# Trigram transitions, interpolated with bigram and unigram. The weights come from counts
# ("deleted interpolation", Brants 2000 / TnT), so nothing is tuned on dev.
lams = [0, 0, 0]
for (a, b), cs in trans3.items():
    for c, n in cs.items():
        cand = [(n - 1) / (sum(cs.values()) - 1) if sum(cs.values()) > 1 else 0,
                (trans[b][c] - 1) / (sum(trans[b].values()) - 1) if sum(trans[b].values()) > 1 else 0,
                (tag_count.get(c, n) - 1) / (N - 1)]
        lams[cand.index(max(cand))] += n
lams = [x / sum(lams) for x in lams]
B_TOT = {b: sum(cs.values()) for b, cs in trans.items()}
T_TOT = {ab: sum(cs.values()) for ab, cs in trans3.items()}


def p_uni(c):
    return tag_count[c] / N if c in tag_count else trans["<s>"]["</s>"] / N + 1e-6  # "</s>" has no unigram count


def log_trans(a, b, c, cache={}):
    if (a, b, c) not in cache:
        p3 = trans3[a, b][c] / T_TOT[a, b] if (a, b) in T_TOT else 0
        p2 = trans[b][c] / B_TOT[b] if b in B_TOT else 0
        cache[a, b, c] = math.log(lams[0] * p3 + lams[1] * p2 + lams[2] * p_uni(c) + 1e-12)
    return cache[a, b, c]


def viterbi(ws, ems=None):
    """ems: optional per-position {tag: log emission score}, so later parts can plug in other emission models."""
    best = {("<s>", "<s>"): (0.0, [])}  # state = (prev tag, tag)
    for i, w in enumerate(ws):
        em = ems[i] if ems else log_emit(w, i == 0)
        new = {}
        for (a, b), (s, path) in best.items():
            for c, e in em.items():
                sc = s + log_trans(a, b, c) + e
                if (b, c) not in new or sc > new[b, c][0]:
                    new[b, c] = (sc, path + [c])
        best = new
    return max((s + log_trans(a, b, "</s>"), path) for (a, b), (s, path) in best.items())[1]


if __name__ == "__main__":
    dev = read_tagged(DEV)
    gold = [ts for _, ts in dev]
    print(f"dev baseline (most frequent tag): {accuracy(gold, [baseline(ws) for ws, _ in dev]):.4f}")
    pred = [viterbi(ws) for ws, _ in dev]
    print(f"dev HMM viterbi:                  {accuracy(gold, pred):.4f}")
    known = [(g, p) for (ws, gs), ps in zip(dev, pred) for w, g, p in zip(ws, gs, ps) if lookup(w)]
    unk = [(g, p) for (ws, gs), ps in zip(dev, pred) for w, g, p in zip(ws, gs, ps) if not lookup(w)]
    print(f"  known words {sum(g == p for g, p in known) / len(known):.4f}, "
          f"unknown words {sum(g == p for g, p in unk) / len(unk):.4f} ({len(unk)} tokens)")
    test = read_input(TEST_IN)
    write_tagged(os.path.join(os.path.dirname(__file__), "POS_preds_B-1-1.txt"), test, [viterbi(ws) for ws in test])
