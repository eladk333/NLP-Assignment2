"""Encode tagged data with roberta-base (no training). One vector per word = mean of its word pieces.

Saves, per split: last layer, mean of layers 1-12 (both float16) and, for dev/test/train sample,
the 10 most likely replacements of every word when it is masked.
Usage: python roberta_encode.py vectors|masks
"""
import os
import random
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from b1_1 import HERE, read_tagged, read_words

CACHE = os.path.join(HERE, "data", "roberta")
QUOTES = {"``": '"', "''": '"'}       # penn treebank quotes -> normal text


def splits():
    train = [[w for w, _ in s] for s in read_tagged("train")]
    return {"train": train, "dev": read_words("dev-input"), "test": read_words("test-input")}


def train_sample(n=1500):             # the same sample as in b1_2
    return random.Random(0).sample(range(len(read_tagged("train"))), n)


tok = AutoTokenizer.from_pretrained("roberta-base", add_prefix_space=True)
model = AutoModelForMaskedLM.from_pretrained("roberta-base").eval()


def encode(sents):
    return tok([[QUOTES.get(w, w) for w in s] for s in sents], is_split_into_words=True,
               return_tensors="pt", padding=True, truncation=True, max_length=512)


@torch.inference_mode()
def vectors(sents, name, batch=32):
    start = np.concatenate([[0], np.cumsum([len(s) for s in sents])])
    last = np.zeros((start[-1], 768), dtype=np.float16)
    mean = np.zeros((start[-1], 768), dtype=np.float16)
    order = sorted(range(len(sents)), key=lambda i: len(sents[i]))
    t0 = time.time()
    for a in range(0, len(order), batch):
        ids = order[a:a + batch]
        enc = encode([sents[i] for i in ids])
        hs = model.roberta(**enc, output_hidden_states=True).hidden_states
        for out, H in ((last, hs[-1]), (mean, torch.stack(hs[1:]).mean(0))):
            for b, i in enumerate(ids):
                wid = enc.word_ids(b)
                pos = torch.tensor([p for p, w in enumerate(wid) if w is not None])
                idx = torch.tensor([w for w in wid if w is not None])
                n = len(sents[i])
                v = torch.zeros(n, 768).index_add_(0, idx, H[b, pos])
                v /= torch.bincount(idx, minlength=n).clamp(min=1)[:, None]
                out[start[i]:start[i + 1]] = v.numpy()
        if (a // batch) % 100 == 0:
            print(name, a, "/", len(order), f"{time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(CACHE, name + "_last.npy"), last)
    np.save(os.path.join(CACHE, name + "_mean.npy"), mean)


@torch.inference_mode()
def masks(sents, name, k=10, batch=64):
    items = [(len(s), i, j) for i, s in enumerate(sents) for j in range(len(s))]
    start = np.concatenate([[0], np.cumsum([len(s) for s in sents])])
    ids_out = np.zeros((start[-1], k), dtype=np.int32)
    p_out = np.zeros((start[-1], k), dtype=np.float32)
    items.sort()
    t0 = time.time()
    for a in range(0, len(items), batch):
        chunk = items[a:a + batch]
        enc = encode([[tok.mask_token if x == j else w for x, w in enumerate(sents[i])] for _, i, j in chunk])
        h = model.roberta(**enc).last_hidden_state
        at = [(enc["input_ids"][b] == tok.mask_token_id).nonzero()[0, 0].item() for b in range(len(chunk))]
        logits = model.lm_head(h[torch.arange(len(chunk)), torch.tensor(at)])
        top = torch.softmax(logits, -1).topk(k)
        for b, (_, i, j) in enumerate(chunk):
            ids_out[start[i] + j], p_out[start[i] + j] = top.indices[b].numpy(), top.values[b].numpy()
        if (a // batch) % 100 == 0:
            print(name, "masks", a, "/", len(items), f"{time.time() - t0:.0f}s", flush=True)
    np.savez(os.path.join(CACHE, name + "_masks.npz"), ids=ids_out, p=p_out)


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    s = splits()
    if sys.argv[1] == "vectors":
        for name in ("test", "dev", "train"):
            vectors(s[name], name)
    else:
        for name in ("test", "dev"):
            masks(s[name], name)
        masks([s["train"][i] for i in train_sample()], "trainsample")
