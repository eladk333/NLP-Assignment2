# B.1.3 POS tagging with contextualized vectors (roberta-base)

Code: `b13_roberta.py` (builds on `b11_counts.py`). Predictions: `POS_preds_B-1-3.txt`. No parameters are trained: roberta-base is used as-is, and tags come from nearest-neighbour votes and training counts.

## Results (dev)

| Approach | kNN alone | kNN + HMM |
|---|---|---|
| kNN over all 950k training tokens, first subword, layer 4 (first attempt) | 95.15% | 95.94% |
| same, mean of subwords, layer 8 | 95.20% | 95.67% |
| kNN over training occurrences of the *same word*, mean of subwords, layer 8 (final) | 96.34% | **96.85%** |
| masked-LM substitutes (context only, word hidden) | 79.22% | no gain when added |

For comparison: B.1.1 96.22%, B.1.2 96.63%. As in B.1.2, there is no meaningful train score for a kNN method (every training token finds itself).

## Approach and process

**Encoding.** We ran every train/dev/test sentence through roberta-base (the sentences are already split into words, so we pass the word list with `is_split_into_words=True`) and kept, for every word, its vector from several hidden layers. The vectors are cached on disk.

**First attempt: kNN over all training tokens.** Each dev word was tagged by a similarity-weighted vote of its 10 nearest training tokens (cosine), and the vote was used as the emission score in the B.1.1 trigram-HMM Viterbi, mixed with the word's own tag counts: emission ∝ (0.2 · P(t|w) + 0.8 · vote(t)) / P(t). This was *worse* than B.1.2 (best 95.9%). Looking at the neighbours of errors showed why:

- We used the vector of the word's **first subword** only. For "RTC-owned" that is "RTC", whose neighbours are all "RTC"/NNP. Suffixes carry most of the POS information, so we switched to the mean over the word's subwords (last subword was about the same).
- Neighbours are dominated by **lexical identity and frequency**: frequent look-alike words crowd out the useful neighbours ("raising" → several "raise"/VB). Standardizing the dimensions (RoBERTa has two dominant outlier dimensions, 588 and 77) did not help.

We tried layers 4/6/8/10/12; differences were small (≤ 0.5%). Lower layers and the last layer were slightly better for global kNN.

**Final: same-word kNN.** What the contextual vectors add is *disambiguation in context*. So, as in B.1.2, a known word now only compares itself to training occurrences of the same word (e.g. "that" is compared only with other "that"s, and the 10 most similar contexts vote between IN / DT / WDT). Unknown words fall back to the global kNN. With layer 8 this gives 96.34% alone and 96.85% combined with the HMM, the best so far. Vote weight 0.8 was better than 0.5 or 0.3 here (96.85 / 96.77 / 96.60); layers 4/8/12 were within 0.03%.

**Tried and dropped: masked-LM substitutes.** For each word we replaced it with `<mask>`, took roberta's predicted distribution over the vocabulary, and converted it to a tag distribution using the training counts of the predicted words: P(t | context) = Σ_v P(v | context) · P(t | v). E.g. "a `<mask>` of beans" predicts nouns, so it votes NN. Alone (without seeing the word) this reaches 79%, but adding it to the final system (as an extra weighted log-factor, weights 0.1–0.4) gave no change. The tag-trigram transitions already capture the same context information.

## Why only +0.2% over B.1.2?

Without training a classifier, contextual vectors are used through cosine similarity, which mostly reflects the word and its topic rather than its syntactic role. A large part of the remaining errors are also annotation inconsistencies (NNP vs NNPS for "Securities", "Systems", …) that no method can learn from counts or neighbours.
