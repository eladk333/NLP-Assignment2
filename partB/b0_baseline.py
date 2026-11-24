import sys, itertools, random
exec(open("b0_roberta.py").read().split("# ---------- 1)")[0])
sents = ["I deposited the money at the bank yesterday.", "He swung the bat and hit a home run.",
         "The plant needs water and sunlight.", "They won the football match on Sunday.",
         "What do you mean by that?", "I will call you tomorrow.", "The children go outside to play after school.",
         "She watered the plant on the window sill.", "The program will run for two hours."]
vecs = []
for s in sents:
    enc, offsets, hidden, _ = run(s)
    toks = tok.convert_ids_to_tokens(enc["input_ids"][0])[1:-1]
    for i, t in enumerate(toks, start=1):
        vecs.append((t, hidden[i].numpy()))
random.seed(0)
c = [cos(a[1], b[1]) for a, b in list(itertools.combinations(vecs, 2))]
print(f"RES random token pairs: mean cos={np.mean(c):.3f}, min={np.min(c):.3f}, max={np.max(c):.3f}, n={len(c)}")
