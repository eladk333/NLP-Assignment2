"""B.1.3 POS tagging with roberta-base contextual vectors (no training).
Every training word is encoded in context (layer-8 vector, mean over its subword tokens). A dev/test word is
scored by a similarity-weighted vote of its K nearest training occurrences of the same word (all training tokens
for unknown words); the vote is mixed with the word's tag counts and used as the emission inside the B.1.1
trigram-HMM Viterbi.
Usage: CUDA_VISIBLE_DEVICES=2 python b13_roberta.py  -> prints dev accuracies, writes POS_preds_B-1-3.txt"""
import math, os
from collections import defaultdict
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForMaskedLM
import b11_counts as b

LAYERS, LAYER, POOL, K, W = (4, 8, 12), 8, "mean", 10, 0.8  # ponytail: LAYER picked on dev, see b13_roberta.md
CACHE = os.path.join(os.path.dirname(__file__), "..", "data", "cache")
dev_ = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained("roberta-base", add_prefix_space=True)
model = AutoModel.from_pretrained("roberta-base").to(dev_).eval().half() if dev_ == "cuda" else None


def encode(sents, name, pool=None, bs=64):
    """{layer: (n_words, 768) float16} for all words of all sentences, cached on disk.
    pool: which subword tokens represent a word: "first", "last" or "mean"."""
    pool = pool or POOL
    paths = {l: f"{CACHE}/{name}_{pool}_L{l}.npy" for l in LAYERS}
    if all(os.path.exists(p) for p in paths.values()):
        return {l: np.load(p, mmap_mode="r") for l, p in paths.items()}
    order = sorted(range(len(sents)), key=lambda i: len(sents[i]))  # batch similar lengths together
    chunks = {l: [None] * len(sents) for l in LAYERS}
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        enc = tok([sents[i] for i in idx], is_split_into_words=True, return_tensors="pt", padding=True)
        assert enc.input_ids.shape[1] <= 512
        with torch.no_grad():
            hs = model(**enc.to(dev_), output_hidden_states=True).hidden_states
        for r, i in enumerate(idx):
            wid = enc.word_ids(r)
            pos = defaultdict(list)
            for p, w in enumerate(wid):
                if w is not None:
                    pos[w].append(p)
            assert len(pos) == len(sents[i])
            for l in LAYERS:
                h = hs[l][r].float()
                vecs = [h[pos[w][0]] if pool == "first" else h[pos[w][-1]] if pool == "last" else h[pos[w]].mean(0)
                        for w in range(len(sents[i]))]
                chunks[l][i] = torch.stack(vecs).cpu().numpy().astype(np.float16)
    os.makedirs(CACHE, exist_ok=True)
    for l in LAYERS:
        np.save(paths[l], np.concatenate(chunks[l]))
    return {l: np.load(p, mmap_mode="r") for l, p in paths.items()}


def knn_votes(Q, T, t_tags, k=K, chunk=2048, names=None):
    """For each query row: {tag: similarity-weighted vote share} of its k nearest training rows (cosine).
    t_tags are indices into names (default: the POS tag list)."""
    names = names or TAGS
    T = torch.nn.functional.normalize(torch.from_numpy(np.asarray(T)).to(dev_).float(), dim=1).half()
    tag_ids = torch.tensor(t_tags, device=dev_)
    out = []
    for s in range(0, len(Q), chunk):
        q = torch.nn.functional.normalize(torch.from_numpy(np.asarray(Q[s:s + chunk])).to(dev_).float(), dim=1).half()
        sims, idx = (q @ T.T).topk(k, dim=1)
        for sv, iv in zip(sims.float().clamp(min=0).cpu().numpy(), tag_ids[idx].cpu().numpy()):
            v = defaultdict(float)
            for sim, t in zip(sv, iv):
                v[names[t]] += sim
            tot = sum(v.values()) or 1
            out.append({t: x / tot for t, x in v.items()})
    return out


def knn_votes_same_word(Q, q_words, T, t_words, t_tags, k=K, names=None):
    """Like knn_votes, but a known word only looks at training occurrences of the same word
    (so the vectors are used to disambiguate in context, not to find look-alike words).
    Unknown words fall back to the vote over all training tokens."""
    names = names or TAGS
    votes = knn_votes(Q, T, t_tags, k, names=names)  # global fallback
    t_occ, q_occ = defaultdict(list), defaultdict(list)
    for i, w in enumerate(t_words):
        t_occ[w].append(i)
    for i, w in enumerate(q_words):
        key = w if w in t_occ else w.lower()
        if key in t_occ:
            q_occ[key].append(i)
    for w, qi in q_occ.items():
        ti = t_occ[w]
        Tw = torch.nn.functional.normalize(torch.from_numpy(np.asarray(T[ti], np.float32)).to(dev_), dim=1)
        Qw = torch.nn.functional.normalize(torch.from_numpy(np.asarray(Q[qi], np.float32)).to(dev_), dim=1)
        sims, idx = (Qw @ Tw.T).topk(min(k, len(ti)), dim=1)
        for r, (sv, iv) in enumerate(zip(sims.clamp(min=0).cpu().numpy(), idx.cpu().numpy())):
            v = defaultdict(float)
            for sim, j in zip(sv, iv):
                v[names[t_tags[ti[j]]]] += sim
            tot = sum(v.values()) or 1
            votes[qi[r]] = {t: x / tot for t, x in v.items()}
    return votes


def mlm_tag_dists(sents, name, bs=256):
    """For every word: mask it, take roberta's predicted distribution over the vocabulary for that slot, and turn
    it into a tag distribution P(t | context) = sum_v P(v | context) * P(t | v), where P(t | v) comes from the
    training counts of the predicted word v. Cached on disk as (n_words, n_tags)."""
    path = f"{CACHE}/{name}_mlm.npy"
    if os.path.exists(path):
        return np.load(path)
    mlm = AutoModelForMaskedLM.from_pretrained("roberta-base").to(dev_).eval().half()
    M = np.zeros((len(tok), len(TAGS)), np.float32)  # vocab token -> P(tag | that word), only word-initial tokens
    for v, piece in enumerate(tok.convert_ids_to_tokens(range(len(tok)))):
        if piece.startswith("Ġ"):
            c = b.lookup(piece[1:])
            if c:
                for t, n in c.items():
                    M[v, TAGS.index(t)] = n / sum(c.values())
    M = torch.from_numpy(M).to(dev_)
    items = []  # (input ids with one word masked, mask position)
    for ws in sents:
        pieces = [tok(w, add_special_tokens=False).input_ids for w in ws]  # add_prefix_space -> word-initial form
        for i in range(len(ws)):
            ids = [tok.bos_token_id] + [x for j, p in enumerate(pieces) for x in ([tok.mask_token_id] if j == i else p)]
            items.append((ids + [tok.eos_token_id], 1 + sum(len(p) for p in pieces[:i])))
    out = []
    for s in range(0, len(items), bs):
        batch = items[s:s + bs]
        L = max(len(ids) for ids, _ in batch)
        ids = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x, _ in batch], device=dev_)
        with torch.no_grad():
            logits = mlm(input_ids=ids, attention_mask=(ids != tok.pad_token_id).long()).logits
        probs = logits[torch.arange(len(batch)), [p for _, p in batch]].float().softmax(-1)
        d = probs @ M
        out.append((d / d.sum(1, keepdim=True).clamp(min=1e-9)).cpu().numpy())
    np.save(path, np.concatenate(out))
    return np.load(path)


def emissions(ws, votes, first_pos):
    """Emission scores for one sentence: kNN vote mixed with the B.1.1 tag distribution of the word."""
    ems = []
    for i, w in enumerate(ws):
        c = b.lookup(w)
        prior = ({t: n / sum(c.values()) for t, n in c.items()} if c and sum(c.values()) > 2
                 else b.unk_dist(w, i == 0))
        v = votes[first_pos + i]
        tags = set(prior) | set(v)
        ems.append({t: math.log(((1 - W) * prior.get(t, 0) + W * v.get(t, 0)) / (b.tag_count[t] / b.N) + 1e-12)
                    for t in tags})
    return ems


def tag_all(sents, votes):
    out, pos = [], 0
    for ws in sents:
        out.append(b.viterbi(ws, emissions(ws, votes, pos)))
        pos += len(ws)
    return out


TAGS = b.TAGS
if __name__ == "__main__":
    train_s = [ws for ws, _ in b.train]
    train_t = [TAGS.index(t) for _, ts in b.train for t in ts]
    train_w = [w for ws in train_s for w in ws]
    dev = b.read_tagged(b.DEV)
    dev_s, gold = [ws for ws, _ in dev], [ts for _, ts in dev]
    flat_gold = [t for ts in gold for t in ts]
    test_s = b.read_input(b.TEST_IN)
    TR, DV, TE = (encode(s, n)[LAYER] for s, n in ((train_s, "train"), (dev_s, "dev"), (test_s, "test")))

    def report(name, votes):
        alone = np.mean([max(v, key=v.get) == g for v, g in zip(votes, flat_gold)])
        print(f"{name}: kNN alone {alone:.4f}, kNN + HMM {b.accuracy(gold, tag_all(dev_s, votes)):.4f}", flush=True)

    report("all training tokens", knn_votes(DV, TR, train_t))
    report("same-word occurrences", knn_votes_same_word(DV, [w for ws in dev_s for w in ws], TR, train_w, train_t))
    S = mlm_tag_dists(dev_s, "dev")
    print(f"masked-LM substitutes alone (context only): {np.mean([TAGS[r.argmax()] == g for r, g in zip(S, flat_gold)]):.4f}")
    votes = knn_votes_same_word(TE, [w for ws in test_s for w in ws], TR, train_w, train_t)
    b.write_tagged(os.path.join(os.path.dirname(__file__), "POS_preds_B-1-3.txt"), test_s, tag_all(test_s, votes))
