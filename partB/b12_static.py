"""B.1.2 POS tagging with static vectors (word2vec-google-news-300) on top of the B.1.1 trigram HMM.
Unknown and rare words get their tag distribution from their nearest neighbours in word2vec space
among frequent training words (whose tag distributions we know from counts), mixed with the suffix model.
Usage: python b12_static.py  -> prints dev accuracies, writes POS_preds_B-1-2.txt"""
import math, os, re, sys, zlib
from collections import defaultdict
from functools import lru_cache
import numpy as np
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "partA"))
from a3_common import load
import b11_counts as b

K, MIN_COUNT = 10, 5
kv = load("word2vec-google-news-300")


def vkey(w):
    """The word2vec key for w: as-is, lowercase, digits->'#' (how GoogleNews stores numbers), last hyphen part."""
    for c in (w, w.lower(), re.sub(r"\d", "#", w), w.rsplit("-", 1)[-1], w.rsplit("-", 1)[-1].lower()):
        if c in kv.key_to_index:
            return c


# anchors: training words seen often enough that their tag distribution is reliable
anchors = [w for w, c in b.word_tag.items() if sum(c.values()) >= MIN_COUNT and vkey(w)]
A = np.stack([kv.get_vector(vkey(w), norm=True) for w in anchors])
A_dist = [{t: n / sum(b.word_tag[w].values()) for t, n in b.word_tag[w].items()} for w in anchors]
suffix_dist = b.unk_dist


def knn_dist(w):
    k = vkey(w)
    if k is None:
        return None
    sims = A @ kv.get_vector(k, norm=True)
    top = np.argpartition(-sims, K)[:K]
    out = {}
    for i in top:
        for t, p in A_dist[i].items():
            out[t] = out.get(t, 0) + max(sims[i], 0) * p
    tot = sum(out.values())
    return {t: p / tot for t, p in out.items()} if tot else None


def unk_dist(w, first=False):
    """Average of the neighbour-based and the suffix-based tag distributions."""
    s, v = suffix_dist(w, first), knn_dist(w)
    if v is None:
        return s
    return {t: (s.get(t, 0) + v.get(t, 0)) / 2 for t in set(s) | set(v)}


b.unk_dist = unk_dist  # b11's emission model now uses this for unknown + rare words

# ---- context: disambiguate known ambiguous words by the static vectors of their neighbours ----
OFFSETS, CTX_K, CTX_W = (-2, -1, 1, 2), 10, 0.8


@lru_cache(maxsize=None)
def wvec(w):
    """Unit word2vec vector; words without one (punctuation, sentence boundary) get a fixed random unit vector."""
    k = vkey(w)
    if k is not None:
        return kv.get_vector(k, norm=True)
    v = np.random.default_rng(zlib.crc32(w.encode())).standard_normal(kv.vector_size).astype(np.float32)
    return v / np.linalg.norm(v)


def ctx_vec(ws, i):
    pad = ["<s>", "<s>"] + ws + ["</s>", "</s>"]
    return np.concatenate([wvec(pad[i + 2 + o]) for o in OFFSETS]) / 2  # /2 -> unit norm, cosine = mean slot cosine


occ = defaultdict(list)  # word -> [(sentence, position)] in train
for si, (ws, _) in enumerate(b.train):
    for i, w in enumerate(ws):
        occ[w].append((si, i))


@lru_cache(maxsize=None)
def train_ctx(w):
    """Context matrix and tags of all training occurrences of w."""
    X = np.stack([ctx_vec(b.train[si][0], i) for si, i in occ[w]])
    return X, [b.train[si][1][i] for si, i in occ[w]]


def emissions(ws):
    """B.1.1 emissions, except for known ambiguous words: P(t|w) is mixed with a vote of the
    CTX_K training occurrences of w whose context is most similar."""
    ems = []
    for i, w in enumerate(ws):
        key = w if w in b.word_tag else w.lower()
        c = b.word_tag.get(key)
        if not c or len(c) < 2 or sum(c.values()) < 3:
            ems.append(b.log_emit(w, i == 0)); continue
        X, tags = train_ctx(key)
        sims = X @ ctx_vec(ws, i)
        top = np.argsort(-sims)[:CTX_K]
        vote = defaultdict(float)
        for j in top:
            vote[tags[j]] += max(sims[j], 0)
        tot, n = sum(vote.values()) or 1, sum(c.values())
        ems.append({t: math.log(((1 - CTX_W) * c[t] / n + CTX_W * vote[t] / tot) / (b.tag_count[t] / b.N))
                    for t in c})
    return ems

if __name__ == "__main__":
    dev = b.read_tagged(b.DEV)
    gold = [ts for _, ts in dev]
    pred = [b.viterbi(ws) for ws, _ in dev]
    print(f"dev trigram HMM + word2vec neighbours: {b.accuracy(gold, pred):.4f}")
    pred = [b.viterbi(ws, emissions(ws)) for ws, _ in dev]
    print(f"  + context-vector kNN for ambiguous words: {b.accuracy(gold, pred):.4f}")
    unk = [(g, p) for (ws, gs), ps in zip(dev, pred) for w, g, p in zip(ws, gs, ps) if not b.lookup(w)]
    print(f"  unknown words {sum(g == p for g, p in unk) / len(unk):.4f} ({len(unk)} tokens)")
    test = b.read_input(b.TEST_IN)
    b.write_tagged(os.path.join(os.path.dirname(__file__), "POS_preds_B-1-2.txt"), test, [b.viterbi(ws, emissions(ws)) for ws in test])
