"""B.2 - encode the NER data with roberta-base (frozen). One vector per word = mean of its word pieces.
For every sentence we save vectors for: the sentence alone ("sent"), and the sentence together with the
sentences around it in the same document ("doc"). For each: last layer and mean of layers 1-12."""
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "data-ner")
CACHE = os.path.join(HERE, "data", "roberta-ner")
MAX = 510                                   # word pieces per input (without <s> </s>)


def read_tagged(name):
    """the files mark a span start with I-X (B-X only after a span of the same type); we use B-X for every start"""
    out = []
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        for line in f:
            s, prev = [], "O"
            for x in line.split():
                w, t = x.rsplit("/", 1)
                if t[0] == "I" and (prev == "O" or prev[2:] != t[2:]):
                    t = "B" + t[1:]
                s.append((w, t))
                prev = t
            out.append(s)
    return out


def read_words(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return [line.split() for line in f]


def splits():
    return {"train": [[w for w, _ in s] for s in read_tagged("train")],
            "dev": [[w for w, _ in s] for s in read_tagged("dev")], "test": read_words("test.blind")}


def documents(sents):
    """document number of every sentence"""
    d, out = -1, []
    for s in sents:
        d += s[0] == "-DOCSTART-"
        out.append(d)
    return out


@torch.inference_mode()
def vectors(sents, name, mode, tok, model, batch=16):
    start = np.concatenate([[0], np.cumsum([len(s) for s in sents])])
    res = {k: np.zeros((start[-1], 768), dtype=np.float16) for k in ("last", "mean")}
    pieces = [[tok(w, add_special_tokens=False)["input_ids"] or [tok.unk_token_id] for w in s] for s in sents]
    doc = documents(sents)
    items = []
    for i, p in enumerate(pieces):
        me = [x for w in p for x in w]
        left, right = [], []
        if mode == "doc":                   # add whole sentences around, as long as they fit
            a, b, room = i - 1, i + 1, MAX - len(me)
            while True:
                grew = False
                for side in (0, 1):
                    j = a if side == 0 else b
                    if 0 <= j < len(sents) and doc[j] == doc[i] and sents[j][0] != "-DOCSTART-":
                        q = [x for w in pieces[j] for x in w]
                        if len(q) <= room:
                            room -= len(q)
                            grew = True
                            if side == 0:
                                left, a = q + left, a - 1
                            else:
                                right, b = right + q, b + 1
                if not grew:
                    break
        items.append(([tok.bos_token_id] + left + me[:MAX] + right + [tok.eos_token_id], 1 + len(left)))
    order = sorted(range(len(sents)), key=lambda i: len(items[i][0]))
    t0 = time.time()
    for a in range(0, len(order), batch):
        ids = order[a:a + batch]
        L = max(len(items[i][0]) for i in ids)
        x = torch.full((len(ids), L), tok.pad_token_id)
        for b, i in enumerate(ids):
            x[b, :len(items[i][0])] = torch.tensor(items[i][0])
        hs = model(input_ids=x, attention_mask=(x != tok.pad_token_id).long(), output_hidden_states=True).hidden_states
        for key, H in (("last", hs[-1]), ("mean", torch.stack(hs[1:]).mean(0))):
            for b, i in enumerate(ids):
                p = items[i][1]
                for j, w in enumerate(pieces[i]):
                    res[key][start[i] + j] = H[b, p:p + len(w)].mean(0).numpy()
                    p += len(w)
        if (a // batch) % 50 == 0:
            print(name, mode, a, "/", len(order), f"{time.time() - t0:.0f}s", flush=True)
    for key in res:
        assert np.isfinite(res[key]).all()
        np.save(os.path.join(CACHE, f"{name}_{mode}_{key}.npy"), res[key])


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("roberta-base", add_prefix_space=True)
    model = AutoModel.from_pretrained("roberta-base").eval()
    S = splits()
    for mode in ("sent", "doc"):
        for name in ("test", "dev", "train"):
            vectors(S[name], name, mode, tok, model)
