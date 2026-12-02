"""B.1.3, submitted version: same-word neighbors in context (roberta) + counts + Viterbi. No training.
Usage: python b1_3b.py [--final]   (needs roberta_encode.py and b1_3.py to have run; --final skips the comparison)"""
import sys
from b1_3 import *

def same_word(kind, zscore, queries, tg, own=None):
    """for every query token: K most similar train occurrences of the SAME word (-1 = none)"""
    T = load("train_" + kind); mu, sd = (T.mean(0), T.std(0)) if zscore else (0., 1.)
    T = torch.nn.functional.normalize((T - mu) / sd, dim=1)
    out = {}
    for name, (words, sel) in queries.items():
        Q = T[sel] if name == "train" else torch.nn.functional.normalize((load(f"{name}_{kind}") - mu) / sd, dim=1)
        res = np.full((len(words), K), -1, dtype=np.int64)
        by = {}
        for i, w in enumerate(words): by.setdefault(w, []).append(i)
        for w, qi in by.items():
            if w not in tg.occ: continue
            o = tg.occ[w]; To = T[torch.from_numpy(o)]
            for a in range(0, len(qi), 2000):
                q = qi[a:a + 2000]; S = Q[torch.tensor(q)] @ To.T
                if name == "train":
                    for r, i in enumerate(q):
                        lo, hi = own[sel[i]]; l, h = np.searchsorted(o, [lo, hi]); S[r, l:h] = -9
                top = S.topk(min(K, len(o)), dim=1)
                ids = np.where(top.values.numpy() > -5, o[top.indices.numpy()], -1)
                res[q, :ids.shape[1]] = ids
        out[name] = res
        print("same", kind, zscore, name, flush=True)
    return out

class SameTagger(RobertaTagger):
    mode = {}
    def wb(self, votes, backoff):
        n, k = sum(votes.values()), len(votes)
        return {t: (votes.get(t, 0) + k * p) / (n + k) for t, p in backoff.items()} if n else backoff
    def norm(self, d):
        z = sum(d.values()); return {t: p / z for t, p in d.items()}
    def local(self, ws, padded, i, neighbors):
        m = self.mode; p = self.pos + i; w = ws[i]; first = i == 0
        self.use_context = False
        lex = self.lexical(w, first)
        ids = [j for j in self.same[p] if j >= 0]
        sv = Counter(self.tags[x] for x in self.gold[ids])
        gv = Counter(self.tags[x] for x in self.gold[self.nn[p]])
        if m["general"]:                          # any-word neighbors as independent evidence
            q = self.wb(gv, self.uni); lexg = self.norm({t: lex[t] * q[t] / self.uni[t] for t in lex})
            if m["general"] == "rare": lexg = lexg if self.word.n[w] < K else lex
        else: lexg = lex
        # known words: votes of the same word in similar contexts, backed off to the estimate above
        s = self.wb(sv, lexg)
        if m["counts"]:                           # + exact previous / next word counts
            a = self.prev_w.smooth((padded[i], w), lex); b = self.next_w.smooth((w, padded[i + 2]), lex)
            s = {t: s[t] * a[t] * b[t] / lex[t] ** 2 for t in s}
        if self.use_masks:
            c = Counter()
            for j, pr in zip(self.mask_ids[p], self.mask_p[p]):
                v = self.piece(j)
                if v in self.word.c:
                    for t, x in self.word.c[v].items(): c[t] += K * float(pr) * x / self.word.n[v]
            if c: q = self.wb(c, self.uni); s = {t: s[t] * q[t] / self.uni[t] for t in s}
        return s
    def plain(self, ws):
        padded = [START] + ws + [START]; out = []
        for i in range(len(ws)):
            d = self.local(ws, padded, i, True); out.append(max(d, key=d.get))
        return out

if __name__ == "__main__":
    train, dev, test = read_tagged("train"), read_tagged("dev"), read_words("test-input")
    off = np.concatenate([[0], np.cumsum([len(s) for s in train])]); sample = train_sample()
    sel = np.concatenate([np.arange(off[i], off[i + 1]) for i in sample])
    own = {p: (off[i], off[i + 1]) for i in sample for p in range(off[i], off[i + 1])}
    tr_g = [train[i] for i in sample]
    W = {"dev": [[w for w, _ in s] for s in dev], "test": test, "train": [[w for w, _ in s] for s in tr_g]}
    tg = SameTagger(train, [w for s in dev for w, _ in s] + [w for s in test for w in s])
    Q = {n: ([w for s in W[n] for w in s], sel) for n in W}
    NN, SW = {}, {}
    for key in [("last", False), ("last", True), ("mean", True)]:
        f = os.path.join(CACHE, "same_%s_%d.npz" % key)
        if not os.path.exists(f): np.savez(f, **same_word(*key, Q, tg, own))
        SW[key] = dict(np.load(f)); NN[key] = dict(np.load(os.path.join(CACHE, "nn_%s_%d.npz" % key)))
    M = {n: np.load(os.path.join(CACHE, f + "_masks.npz")) for n, f in (("dev", "dev"), ("test", "test"), ("train", "trainsample"))}
    M = {n: (m["ids"], m["p"]) for n, m in M.items()}
    vit = lambda ws: tg.viterbi(ws, neighbors=True)
    G = {"dev": dev, "train": tr_g}
    def run(split, key, mode, method, masks):
        tg.nn, tg.same, (tg.mask_ids, tg.mask_p), tg.use_masks, tg.mode, tg.pos = NN[key][split], SW[key][split], M[split], masks, mode, 0
        out = []
        for ws in W[split]: out.append(method(ws)); tg.pos += len(ws)
        return out
    L0, L1, A = ("last", False), ("last", True), ("mean", True)
    none, rare, full = dict(general=0, counts=0), dict(general="rare", counts=0), dict(general=1, counts=0)
    C = lambda d: dict(d, counts=1)
    steps = [("a same-word last raw", L0, none, tg.plain, 0), ("b same-word last std", L1, none, tg.plain, 0),
             ("c same-word mean std", A, none, tg.plain, 0),
             ("d mean + general(rare)", A, rare, tg.plain, 0), ("e last raw + general(rare)", L0, rare, tg.plain, 0),
             ("f d + viterbi", A, rare, vit, 0), ("g d + counts + viterbi", A, C(rare), vit, 0),
             ("h d + masks", A, rare, tg.plain, 1), ("i f + masks", A, rare, vit, 1),
             ("j g + masks", A, C(rare), vit, 1), ("k e + viterbi", L0, rare, vit, 0), ("l e + counts + viterbi", L0, C(rare), vit, 0),
             ("m g with general(all)", A, C(full), vit, 0)]
    final = steps[-1]
    with open(os.path.join(HERE, 'POS_preds_B-1-3.txt'), 'w', encoding='utf-8') as f:
        for ws, ts in zip(test, run('test', *final[1:])):
            f.write(' '.join(f'{w}/{t}' for w, t in zip(ws, ts)) + '\n')
    if '--final' in sys.argv:
        steps = [final]
    for name, key, mode, method, masks in steps:
        r = {}
        for sp in ("dev", "train"):
            it = iter(run(sp, key, mode, method, masks)); r[sp] = evaluate(G[sp], lambda ws: next(it), tg.word.c)
        print("DEV acc=%.2f known=%.2f unknown=%.2f | TRAIN %.2f | %s" % (r["dev"] + (r["train"][0], name)), flush=True)
