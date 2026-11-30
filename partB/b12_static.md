# B.1.2 POS tagging with static word vectors

Code: `b12_static.py` (builds on `b11_counts.py`). Vectors: `word2vec-google-news-300`. Predictions: `POS_preds_B-1-2.txt`. No model is trained: vectors are used only for nearest-neighbour lookups, and all tag statistics are counts from the training file.

## Results (dev)

| Approach | Dev |
|---|---|
| B.1.1 trigram HMM (starting point) | 96.22% |
| + word2vec neighbours for unknown/rare words | 96.24% |
| + context-vector kNN for ambiguous known words (final) | **96.63%** |

Unknown-word accuracy went from 89.6% to 90.8%.

We do not report a train score here: the kNN step looks up training occurrences, so on training sentences each token would find itself as its own nearest neighbour and the score would be meaningless.

## Approach and process

We kept the B.1.1 trigram HMM + Viterbi and used vectors to improve its emission scores P(w|t), in two places.

**1. Unknown and rare words.** In B.1.1 these were guessed from suffix + shape only. Now we also look at the word's 10 nearest neighbours in word2vec, among training words seen ≥ 5 times (so their tag distribution is reliable from counts). Their tag distributions are averaged, weighted by cosine similarity, and then averaged 50/50 with the suffix distribution. To find a vector we try the word as-is, lowercase, digits replaced by `#` (how GoogleNews stores numbers), and for hyphenated words the last part (`red-haired` → `haired`). 81% of unknown dev tokens have a vector this way.

This helped unknown words (+1.2%), but they are only 2.3% of dev tokens, so the overall gain was tiny. Looking at the errors, ~85% are on *frequent* ambiguous words (that, more, as, VBD/VBN pairs…), so that is where we went next.

**2. Ambiguous known words.** For a word that has more than one tag in train, we represent each occurrence by its context: the word2vec vectors of the words at positions −2, −1, +1, +2, concatenated (each slot unit-normalized; words without a vector, e.g. punctuation and sentence boundaries, get a fixed random vector per string so that `,` always matches `,`). For a dev/test occurrence, we compare its context to all training occurrences of *the same word*, take the 10 most similar, and let them vote on the tag (weighted by similarity). The emission becomes

P(t | w, context) = 0.2 · P(t | w) [counts] + 0.8 · vote(t)

divided by P(t), and Viterbi still combines it with the trigram transitions. Unlike the HMM, this sees the *right* context and generalizes across similar words (e.g. "a can of", "the can of").

We tried a few settings on dev (vote weight 0.5/0.8, k = 10/20/50, window ±1/±2/±3). All were within 0.15% of each other (96.48–96.63%); we kept vote weight 0.8, k = 10, window ±2.
