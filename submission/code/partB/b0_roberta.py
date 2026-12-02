import re
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

tok = AutoTokenizer.from_pretrained("roberta-base")
model = AutoModelForMaskedLM.from_pretrained("roberta-base").eval()


def run(sentence):
    enc = tok(sentence, return_tensors="pt", return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0]
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    hidden = out.hidden_states[-1][0]          # last layer, (seq_len, 768)
    return enc, offsets, hidden, out.logits[0]


def word_vec(sentence, word):
    """last-layer vector of `word` (mean over its word pieces if it has several)"""
    _, offsets, hidden, _ = run(sentence)
    m = re.search(r"\b" + re.escape(word) + r"\b", sentence, re.IGNORECASE)
    s, e = m.span()
    idx = [i for i, (a, b) in enumerate(offsets.tolist()) if b > a and a < e and b > s]
    return hidden[idx].mean(0).numpy()


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# ---------- 1) "I am so <mask>" ----------
sent = "I am so <mask>"
enc, offsets, hidden, logits = run(sent)
tokens = tok.convert_ids_to_tokens(enc["input_ids"][0])
print("RES tokens:", tokens)
probs = torch.softmax(logits, dim=-1)
for name, i in [("am", tokens.index("Ġam")), ("<mask>", tokens.index("<mask>"))]:
    v = hidden[i].numpy()
    print(f"RES vector for '{name}' (token position {i}): dim={v.shape[0]}, norm={np.linalg.norm(v):.2f}, first 5 values={np.round(v[:5], 3).tolist()}")
    top = torch.topk(probs[i], 5)
    print(f"RES top-5 predictions at '{name}':",
          ", ".join(f"{tok.decode([t]).strip()!r} ({p:.4f})" for p, t in zip(top.values.tolist(), top.indices.tolist())))

# ---------- 2) & 3) same word, similar / different contexts ----------
pairs = [
    ("bank", "I deposited the money at the bank yesterday.", "She opened a savings account at the bank."),
    ("bank", "I deposited the money at the bank yesterday.", "We had a picnic on the bank of the river."),
    ("bat",  "He swung the bat and hit a home run.", "A bat flew out of the dark cave."),
    ("bat",  "He swung the bat and hit a home run.", "She picked up the bat and stepped to the plate."),
    ("light","Turn on the light, it is too dark in here.", "The lamp gives off a bright light."),
    ("light","Turn on the light, it is too dark in here.", "The box was very light so I carried it easily."),
    ("play", "The children go outside to play after school.", "The kids love to play in the garden."),
    ("play", "The children go outside to play after school.", "We saw a Shakespeare play at the theatre."),
    ("spring","The flowers bloom in the spring.", "Spring is my favorite season of the year."),
    ("spring","The flowers bloom in the spring.", "The bed has a broken metal spring."),
    ("plant","The plant needs water and sunlight.", "She watered the plant on the window sill."),
    ("plant","The plant needs water and sunlight.", "The company will close its car plant next year."),
    ("match","They won the football match on Sunday.", "The tennis match lasted three hours."),
    ("match","They won the football match on Sunday.", "Strike a match to light the candle."),
    ("left", "Turn left at the next corner.", "The house is on your left side."),
    ("left", "Turn left at the next corner.", "She left the room without saying a word."),
    ("run",  "I like to run in the park every morning.", "He goes for a run before breakfast."),
    ("run",  "I like to run in the park every morning.", "The program will run for two hours."),
    ("the",  "The dog barked loudly.", "She read the book in the evening."),
]
print()
for w, a, b in pairs:
    print(f"RES cos[{w}] = {cos(word_vec(a, w), word_vec(b, w)):.4f} | {a}  ||  {b}")

# ---------- 4) words vs tokens ----------
print()
for s in ["The electrophysiologist was unbelievably unenthusiastic about tokenization.",
          "Unfortunately, the antidisestablishmentarianism debate overshadowed everything."]:
    enc = tok(s)
    t = tok.convert_ids_to_tokens(enc["input_ids"])[1:-1]
    print(f"RES n={len(s.split())} words, m={len(t)} tokens: {t}")
