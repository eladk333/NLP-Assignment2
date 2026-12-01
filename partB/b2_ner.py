"""B.2 NER without training: roberta-base kNN votes (all training tokens + same-word occurrences), smoothed over
each document, mixed with word/tag counts and decoded with a tag-bigram Viterbi; then entities are split at "and".
Usage: CUDA_VISIBLE_DEVICES=2 python b2_ner.py  -> dev precision/recall/F1 (ner_eval.py), writes NER_preds.txt"""
import math, os, subprocess, sys
from collections import Counter, defaultdict
import numpy as np
import b13_roberta as r
from pos_common import read_tagged, read_input, write_tagged

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "data-ner")
EVAL = os.path.join(HERE, "..", "assignemnt", "ner_eval.py")
LAYER, K, W = 8, 10, 0.5

# IOB1: B-X only marks a second entity right after one of the same type (72 of 34k entity tokens in train).
# Its tiny prior gets hugely amplified when dividing votes by P(t), so we fold B-X into I-X and never predict B-.
train = [(ws, [t.replace("B-", "I-") for t in ts]) for ws, ts in read_tagged(f"{DATA}/train")]
word_tag, tag_count, trans = defaultdict(Counter), Counter(), defaultdict(Counter)
for ws, ts in train:
    for w, t in zip(ws, ts):
        word_tag[w][t] += 1
        tag_count[t] += 1
    for a, b in zip(["<s>"] + ts, ts + ["</s>"]):
        trans[a][b] += 1
TAGS = sorted(tag_count)
N = sum(tag_count.values())


def log_trans(a, b):  # ponytail: bigram + tiny unigram mass so unseen transitions are possible but rare
    return math.log(0.999 * trans[a][b] / sum(trans[a].values()) + 0.001 * tag_count.get(b, 1) / N)


LT = {(a, b): log_trans(a, b) for a in TAGS + ["<s>"] for b in TAGS + ["</s>"]}


def viterbi(ems):
    best = {"<s>": (0.0, [])}
    for em in ems:
        best = {t: max((s + LT[p, t] + e, path + [t]) for p, (s, path) in best.items()) for t, e in em.items()}
    return max((s + LT[p, "</s>"], path) for p, (s, path) in best.items())[1]


def emissions(ws, votes, pos):
    """kNN vote mixed with P(t|w) from counts (if the word was seen), divided by P(t)."""
    ems = []
    for i, w in enumerate(ws):
        v, c = votes[pos + i], word_tag.get(w)
        p = {t: (1 - W) * c[t] / sum(c.values()) + W * v.get(t, 0) for t in TAGS} if c else v
        ems.append({t: math.log(p.get(t, 0) / (tag_count[t] / N) + 1e-9) for t in TAGS})
    return ems


def entity_runs(ts):
    """(start, end) of maximal runs of the same non-O tag."""
    i = 0
    while i < len(ts):
        j = i + 1
        while j < len(ts) and ts[i] != "O" and ts[j] == ts[i]:
            j += 1
        if ts[i] != "O":
            yield i, j
        i = j


GAZ = {" ".join(ws[i:j]) for ws, ts in train for i, j in entity_runs(ts)}  # entity strings seen in train


def split_and(ws, ts):
    """'Lotte and Hyundai' -> two entities, unless the whole string is a known entity ('Test and County Cricket Board')."""
    ts = list(ts)
    for i, j in entity_runs(ts):
        if " ".join(ws[i:j]) not in GAZ:
            for k in range(i + 1, j - 1):
                if ws[k] == "and":
                    ts[k] = "O"
    return ts


def doc_smooth(sents, votes):
    """A capitalized word that occurs several times in one document gets the average of its votes there
    (news articles use a name consistently: 'Portsmouth' is either the club or the city in the whole article)."""
    out, pos, doc = list(votes), 0, []

    def flush():
        by = defaultdict(list)
        for p, w in doc:
            if w[:1].isupper():
                by[w].append(p)
        for ps in by.values():
            if len(ps) > 1:
                avg = {t: sum(votes[p].get(t, 0) for p in ps) / len(ps) for t in TAGS}
                for p in ps:
                    out[p] = avg

    for ws in sents:
        if ws[0] == "-DOCSTART-":
            flush()
            doc = []
        doc += [(pos + i, w) for i, w in enumerate(ws)]
        pos += len(ws)
    flush()
    return out


def all_votes(Q, sents, TR, train_w, train_t):
    """50/50 mix of the global kNN vote and the same-word kNN vote, then smoothed per document."""
    g = r.knn_votes(Q, TR, train_t, k=K, names=TAGS)
    sw = r.knn_votes_same_word(Q, [w for ws in sents for w in ws], TR, train_w, train_t, k=K, names=TAGS)
    return doc_smooth(sents, [{t: (x.get(t, 0) + y.get(t, 0)) / 2 for t in TAGS} for x, y in zip(g, sw)])


def tag_all(sents, votes):
    out, pos = [], 0
    for ws in sents:
        out.append(split_and(ws, viterbi(emissions(ws, votes, pos))))
        pos += len(ws)
    return out


def evaluate(gold_path, sents, tags):
    path = f"{HERE}/../data/ner_dev_pred.txt"
    write_tagged(path, sents, tags)
    out = subprocess.run([sys.executable, EVAL, gold_path, path], capture_output=True, text=True).stdout.strip()
    line = next(l for l in out.splitlines() if l.startswith("All-types"))
    p, rec = (float(x.split(":")[1]) for x in line.split()[1:3])
    return f"{out}\nAll-types F1: {2 * p * rec / (p + rec):.4f}"


if __name__ == "__main__":
    dev = read_tagged(f"{DATA}/dev")
    dev_s = [ws for ws, _ in dev]
    test_s = read_input(f"{DATA}/test.blind")
    train_w = [w for ws, _ in train for w in ws]
    train_t = [TAGS.index(t) for _, ts in train for t in ts]
    TR = r.encode([ws for ws, _ in train], "ner_train")[LAYER]
    DV = r.encode(dev_s, "ner_dev")[LAYER]
    TE = r.encode(test_s, "ner_test")[LAYER]

    print("dev:\n" + evaluate(f"{DATA}/dev", dev_s, tag_all(dev_s, all_votes(DV, dev_s, TR, train_w, train_t))))
    write_tagged(f"{HERE}/NER_preds.txt", test_s, tag_all(test_s, all_votes(TE, test_s, TR, train_w, train_t)))
