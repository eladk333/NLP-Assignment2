import itertools, sys
sys.argv = ["x"]
exec(open("b0_roberta.py").read().split("# ---------- 1)")[0])   # reuse helpers only

cands = {
 "can":   ["You can swim very well.", "He drank a can of cold soda.", "Please can you help me?", "She put the beans in a tin can."],
 "saw":   ["I saw a bird in the tree.", "He cut the wood with a rusty saw.", "We saw the movie last night."],
 "like":  ["I like pizza very much.", "He runs like the wind.", "It looks like rain today.", "She was, like, so surprised."],
 "bank":  ["The plane had to bank sharply to the left.", "I deposited money at the bank.", "He sat on the grassy bank of the river."],
 "fall":  ["Leaves fall from the trees in autumn.", "I will see you in the fall.", "Be careful not to fall off the ladder."],
 "park":  ["We went for a walk in the park.", "Please park the car outside.", "The amusement park opens at nine."],
 "right": ["You are absolutely right about that.", "Turn right at the lights.", "Everyone has the right to free speech."],
 "close": ["Please close the door behind you.", "The shop is very close to my house.", "The deal will close next week."],
 "set":   ["Set the table before dinner.", "She bought a new set of dishes.", "The sun will set soon."],
 "will":  ["I will call you tomorrow.", "Will is my best friend.", "He left her everything in his will."],
 "back":  ["He hurt his back lifting the box.", "I will be back soon.", "She looked back at the house."],
 "mean":  ["What do you mean by that?", "He is so mean to his sister.", "The mean temperature was ten degrees."],
 "the":   ["The", "I think the end of the story is the best part.", "What is the?"],
 "I":     ["I am happy.", "Chapter I begins with a storm.", "The letter I is a vowel."],
 "it":    ["It is raining outside.", "I bought it yesterday.", "Who is it? It is me."],
}
res = []
for w, sents in cands.items():
    vecs = {s: word_vec(s, w) for s in sents}
    for a, b in itertools.combinations(sents, 2):
        res.append((cos(vecs[a], vecs[b]), w, a, b))
res.sort()
print("RES --- lowest 12")
for c, w, a, b in res[:12]: print(f"RES {c:.4f} [{w}] {a}  ||  {b}")
print("RES --- highest 6")
for c, w, a, b in res[-6:]: print(f"RES {c:.4f} [{w}] {a}  ||  {b}")
