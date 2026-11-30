# B.1.1 POS tagging without word vectors

Code: `b11_counts.py` (uses `pos_common.py`). Predictions: `POS_preds_B-1-1.txt`. Everything is relative-frequency counts from the training file; nothing is tuned on dev.

## Results

| Approach | Train* | Dev |
|---|---|---|
| Most frequent tag, unknown words → NN | | 90.6% |
| Most frequent tag, unknown words → suffix/shape guess | 93.8% | 92.5% |
| Bigram HMM + Viterbi | | 95.8% |
| Trigram HMM + Viterbi (final) | 97.4% | **96.2%** |

\*Train accuracy measured on the first 3000 training sentences (these are also counted in the model, so it is optimistic).

Final model on dev: known words 96.4%, unknown words 89.6% (877 unknown tokens, ~2.3% of dev).

## Approach and process

1. **Baseline.** For each word, take its most frequent tag in train. Unknown words get NN: 90.6%. If a word is not found, we also try its lowercase form (sentence-initial capitals).
2. **Unknown words.** Unseen words behave like *rare* words, so we count tags of training words seen ≤ 2 times, keyed by a signature = (shape, suffix). Shape is one of: has digit, has hyphen (capitalized or not), all caps, capitalized at sentence start, capitalized, lowercase. We back off from the longest suffix (4 chars) to shorter ones until the signature was seen ≥ 5 times. This raises the baseline to 92.5%.
3. **Context: HMM + Viterbi.** The baseline ignores context ("can" is always MD). We count tag transitions and word/tag pairs, and decode with Viterbi: argmax ∏ P(t_i | t_{i-2}, t_{i-1}) · P(w_i | t_i).
   - Unknown words: P(w|t) ∝ P(t|signature) / P(t) (Bayes; the P(w) term is the same for all tags at a position).
   - Rare known words (≤ 2 occurrences): their observed tags may not include the right one, so we add one pseudo-count spread according to the signature distribution.
   - Transitions: trigram, interpolated with bigram and unigram. The interpolation weights are computed from the counts themselves with *deleted interpolation* (TnT, Brants 2000), not tuned.
   - Bigram → trigram gave +0.4%; the rare-word smoothing and sentence-initial shape gave another ~0.1%.

## Remaining errors

Most frequent confusions on dev: NNP→NNPS, NN↔JJ, VBD↔VBN, RB→IN, VBN→JJ. The NNP/NNPS errors are mostly annotation inconsistency: e.g. "Securities" is tagged NNPS 151 times and NNP 99 times in train, and similarly for "Systems", "Motors", "Airlines". VBD/VBN and NN/JJ need longer-range context than two previous tags, which is what the vector-based parts should help with.
