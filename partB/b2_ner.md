# B.2 Named entity recognition

Code: `b2_ner.py` (uses `encode` and the kNN functions from `b13_roberta.py`). Predictions: `NER_preds.txt`. No training: roberta-base is used as-is, everything else is counts, nearest-neighbour votes and Viterbi decoding.

## Why not per-token accuracy

Example: a 20-word sentence with one entity, "New York", where all words are O except gold `New/I-LOC York/I-LOC`. If we predict `New/O York/I-LOC`, per-token accuracy is 19/20 = 95%, but the only gold span (New York, LOC) is not found, and we predicted a wrong span (York, LOC): precision = recall = F1 = 0. Since ~83% of tokens are O, even tagging everything O gets 83% accuracy with F1 = 0. So we report span precision / recall / F1 (`ner_eval.py`).

## Results (dev, span-level)

| Step | Precision | Recall | F1 |
|---|---|---|---|
| kNN vote alone (argmax per token), layer 8 | 83.7 | 87.3 | 85.4 |
| + word/tag counts + tag-bigram Viterbi | 88.8 | 89.7 | 89.2 |
| vote weight 0.5 instead of 0.8 | | | 89.7 |
| + document-level smoothing of votes | | | 90.1 |
| + same-word kNN mixed with global kNN | | | 90.3 |
| + fold B-X into I-X | | | 90.4 |
| + split entities at "and" unless known (final) | 90.6 | 90.9 | **90.8** |

Final per type (P / R): PER 95.6 / 96.4, LOC 93.2 / 92.1, ORG 84.5 / 88.1, MISC 84.5 / 82.1. As in B.1.2/B.1.3 we have no meaningful train score (each training token is its own nearest neighbour).

## Approach and process

**Base: the B.1.3 method with NER tags.** Every train/dev/test sentence is encoded with roberta-base (layer 8, mean over a word's subword tokens). Each dev/test token gets a similarity-weighted vote from its 10 nearest training tokens (cosine). The vote is mixed with the word's own tag counts (if it was seen in train), divided by P(t), and decoded with a tag-bigram Viterbi (transition counts from train), which keeps spans contiguous. Unlike POS, here we search over *all* training tokens: most test entities are unseen names, and roberta places "Simmons" in "Phil Simmons took four wickets" close to other person names in similar contexts.

Settings tried on dev: layers 4/8/12 (8 best by 1–2 F1), k = 5/10/30 (10 best), vote weight 0.5/0.8/1.0 (0.5 best), concatenating layers 4+8+12 (no gain).

**Error analysis and fixes.** We split the dev errors into wrong type, wrong boundary, missed, and spurious entities, and looked at examples:

- *Document consistency.* Many type errors are names whose type depends on the article: "Portsmouth", "Bristol" are ORG (football clubs) in sports reports and LOC elsewhere. Within one document (between `-DOCSTART-` lines) a capitalized word that occurs several times gets the average of its votes, so evidence from clearer mentions is shared. +0.4 F1.
- *Same-word kNN.* As in B.1.3, a seen word also votes from training occurrences of the same word, which helps ambiguous names (Washington PER/LOC). Mixed 50/50 with the global vote. +0.15 F1.
- *B- tags.* The data is IOB1: `B-X` appears only when two entities of the same type are adjacent (72 times in train). Dividing votes by P(t) amplified any vote for these rare tags, and the decoder split "Minor Counties" into two entities. We fold `B-X` into `I-X` and never predict `B-`.
- *"X and Y".* The most common boundary error was merging "Lotte and Hyundai", "Derbyshire and Surrey" into one ORG, because "and" does appear inside entities in train ("Test and County Cricket Board"). Post-processing: inside a predicted entity, a lowercase "and" is set to O unless the whole entity string appears as an entity in train. +0.4 F1.

**Remaining errors.** Mostly ORG vs LOC for cities/countries that are also sports teams (on dev: "Manchester", "Oxford", "NEW YORK", "LITHUANIA" predicted ORG where gold is LOC, "Northampton" the other way), MISC (events, nationalities, titles) which is the most heterogeneous type, and all-caps headlines, where the cased roberta tokenizer splits words into unusual pieces.
