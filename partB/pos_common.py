"""Shared POS helpers: read/write the word/TAG format, accuracy."""
import os

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "data-pos")
TRAIN, DEV, DEV_IN, TEST_IN = (os.path.join(DATA, f) for f in
                               ("ass2-tagger-train", "ass2-tagger-dev", "ass2-tagger-dev-input", "ass2-tagger-test-input"))


def read_tagged(path):
    sents = []
    for line in open(path, encoding="utf8"):
        pairs = [tok.rsplit("/", 1) for tok in line.split()]
        if pairs:
            sents.append(([w for w, _ in pairs], [t for _, t in pairs]))
    return sents


def read_input(path):
    return [line.split() for line in open(path, encoding="utf8") if line.strip()]


def write_tagged(path, sents, tags):
    with open(path, "w", encoding="utf8") as f:
        for ws, ts in zip(sents, tags):
            f.write(" ".join(f"{w}/{t}" for w, t in zip(ws, ts)) + "\n")


def accuracy(gold, pred):
    n = sum(len(g) for g in gold)
    return sum(a == b for g, p in zip(gold, pred) for a, b in zip(g, p)) / n
