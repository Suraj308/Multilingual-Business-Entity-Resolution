# Business Entity Resolution: Methodology

Team: `<team name>`
Members: `<member 1>`, `<member 2>`, `<member 3>`
Submission: V5 (threshold 0.85), public leaderboard F0.5 = 0.970

## 1. Overview

We treat the problem as assigning every Source 2/3 record to one Source 1 entity, or to none. In the training labels no S2/S3 record belongs to two entities, so this loses nothing, and it means a record can never end up merged into two businesses.

The pipeline has five steps:

1. Normalise names and addresses (including Indian scripts and French addresses).
2. Blocking: each S2/S3 record retrieves up to 15 Source 1 candidates from a hashed-key index.
3. Compute 63 similarity features for every candidate pair.
4. Score the pairs with two gradient-boosted tree models. The second one also sees how the first scored the competing candidates.
5. Give each record to its best candidate if the score is at least 0.85, with at most 5 Source 2 and 6 Source 3 records per entity.

Out-of-fold validation on the training data gives macro F0.5 = 0.97955. Public leaderboard: 0.970.

## 2. Data

| | Source 1 | Source 2 | Source 3 |
|---|---|---|---|
| Train | 2,206,821 | 5,034,616 | 5,285,603 |
| Test | 1,732,544 | 4,887,273 | 5,082,316 |

From the training labels:

- 123,247 Source 1 entities (5.6%) have no match. On average an entity has 3.46 matches (3.67 among those with at least one).
- No S2/S3 id appears under two entities.
- An entity has at most 5 Source 2 matches and at most 6 Source 3 matches.
- About 26% of S2/S3 records match nothing. Many of them look almost like a real entity: the same chain name at another house number ("Andrei's Bakery Summit, 182 Arlene Ct" next to "Andrei's Bakery, 175 Arlene Court"), or one word of the name changed at the same address. Most of our false merges come from records like these.

Noise we saw and had to handle: names in Devanagari or Telugu, "RandomWord dba RealName" and "aka", websites in place of names (www.allegrada.com for Allegra Davies), digits typed for letters (F0ods), reordered address parts, door numbers written as 1-0-2-863 instead of 10-2-863, state names in native script, names replaced by random words while the address stays, and empty addresses.

The test set differs from training in two ways that matter. France appears only in test (259,452 of 1,732,544 Source 1 entities), and there are more S2/S3 records per entity (5.8 against 4.68), so more unmatched decoys.

## 3. Normalisation

Every text field goes through NFKC, transliteration of Indic scripts, accent removal and lowercasing. The Indic Unicode blocks (Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada, Malayalam) share one layout, so a single table indexed by the position inside the block covers all nine. It adds the inherent vowel and drops it at the end of a word.

Rule-based transliteration is rough ("praivet", "kansaltents"), so we also learned a word map from the training labels. Native-script names are aligned word by word with their matched Source 1 names, and a mapping is kept if it occurs at least twice and wins at least 60% of the time. That gave 576 entries (praivet -> private, kansaltents -> consultants, ...). It is only applied to names written in an Indic script.

Names: websites are pulled out into a separate field; for S2/S3 the part after dba/aka replaces the name; & becomes "and"; punctuation is removed; digits inside mostly alphabetic words are turned back into letters (0->o, 1->l, 3->e, 5->s). Next to the full name we keep a "core" name without legal and stop words (inc, llc, ltd, limited, pvt, private, corp, co, sarl, sas, the, and, ...).

Addresses: street words are mapped to one form (street/st/saint -> st, road/rd -> rd, avenue/av -> ave, ...), US and Indian states to one code each, a few Indian city aliases are merged (Bengaluru/Bangalore, Bombay/Mumbai, ...) and filler words are dropped (city, township, near, opp, ...). Numbers are taken without leading zeros. Hyphenated groups are kept both split and joined (10-2-863 gives 10, 2, 863 and 102863), and we also keep one string with all the digits of the address.

France has no labels, so its rules come from reading test records: R / R. -> rue, bd -> boulevard, ch -> chemin, ste / sainte -> st, departments mapped to their region (Nord -> Hauts-de-France, Gironde -> Nouvelle-Aquitaine, ...), and "cedex" and "france" removed. Country is not a model feature, so a country the model has not seen does not break anything.

## 4. Candidate generation / blocking

Since a record can belong to only one entity, we block from the S2/S3 side: each record looks up its best Source 1 candidates.

Every record gets about 17 keys, hashed with CRC32:

- core name tokens, plus all sorted pairs of the first six of them (so word order does not matter)
- the core name with spaces removed and its first six characters, and the same for the website field
- number + word pairs within each comma-separated part of the address
- adjacent word pairs, and words of 3+ letters, within each address part
- the all-digits string and number groups of 3+ digits

Keys are counted on Source 1. A key shared by more than 2.7e-4 x |S1| records (595 on train, 467 on test) is dropped, and the rest get an idf weight log(1 + N/df). A pair's score is the idf sum of its shared keys divided by sqrt(1 + total idf of the Source 1 record). We added that division after noticing that long addresses with many common keys kept winning; on our development sample it raised recall@10 from 0.9859 to 0.9886. The scoring is a sparse matrix product, done in chunks of 20,000 records over 4 processes.

For each record we keep the top 15 candidates and drop any that score below 30% of that record's best.

| | Train | Test |
|---|---|---|
| Candidate pairs | 83,788,594 | 83,894,741 |
| Candidates per S2/S3 record | 8.12 | 8.42 |
| Recall of true pairs | 0.9752 | (no labels) |

On the test set this keeps a fraction of 4.9e-6 of all Source 1 x Source 2/3 pairs (reduction ratio 0.99999514). candidate_pairs.tsv contains exactly this candidate set, and every matched id is one of these candidates.

## 5. Model architecture and feature engineering

### Features

All similarity features are computed on hashed sparse vectors (scikit-learn HashingVectorizer), chunk by chunk.

Stage 1 uses 63 features:

- 10 from blocking: score, normalised score, rank, score relative to the record's best, number of candidates of the record, its best and second-best score, gap to the next candidate, how many records retrieved this entity and how many ranked it first.
- 4 character 3-gram cosines: full name, core name, core name without spaces (or the website), address.
- 24 token overlap features, for name tokens, address tokens and numbers separately: intersection, both set sizes, Jaccard, idf-weighted containment in both directions, idf mass missing on each side.
- 8 one-sided word features, for name and address: words only on the S2/S3 side that never occur in Source 1, words only on that side that do occur in Source 1, the highest idf of the latter, and the highest idf among words only on the Source 1 side.
- 8 exact checks: equal core names, equal after sorting the words, website prefix against the Source 1 name, common prefix of the concatenated names, digit strings equal or contained, house-number difference (log), same state or region.
- 5 record flags: empty address, native-script name, dba/aka, website as name, source.
- 2 chain counts: how many Source 1 entities share the exact core name, for each side.
- 2 name lengths.

The one-sided word features came out of our error analysis. The hardest cases were pairs like "Zu Fgier" (a typo of the real "Zu Fibre") against "Roopant Bus" at the same address as "Roopam Bus" (a different business). Both differ by one word, but a typo produces a word Source 1 has never seen, while a decoy uses a real one.

Stage 2 adds 13 features built from the stage-1 probability p: p itself, its rank among the record's candidates, the record's best p, the best competing p, and whether the pair is the record's best; then, for the Source 1 entity, the sum, max and count (p > 0.5) of p over records whose best candidate it is, the same count within the record's source, the record's rank within that source, the lowest confident p from that source, and the p mass coming from other records. A decoy can look fine on its own and only stand out next to the other records competing for the same entity.

### Models

Both stages are scikit-learn HistGradientBoostingClassifier models trained from scratch: 450 iterations, learning rate 0.08, 127 leaves, at least 50 samples per leaf, L2 1.0, random_state 42.

For training we take 3% of the training Source 1 entities by hash (66,469 entities) and keep every candidate of every record that has one of them as a candidate: 26,129,216 pairs. Keeping full candidate lists means the competition between candidates, and so the metric, behaves the way it does on test. The entities are split into two folds by CRC32 of the id.

In stage 1, each fold's model is trained on 5,000,000 sampled pairs of that fold and predicts the other fold, which gives out-of-fold probabilities for all pairs. Stage 2 is trained on the pairs of the selected entities (1,268,641 and 1,259,152 rows) with the stage-1 features plus the 13 group features, again out-of-fold. Feature matrices are written to a float16 memmap on disk instead of being kept in memory.

### Final assignment

A record goes to its highest-probability entity if the stage-2 probability is at least the threshold. An entity then keeps at most 5 Source 2 and 6 Source 3 records (the most probable ones). The threshold, 0.85, was picked on the out-of-fold predictions of the 66,469 validation entities using the competition metric (macro F0.5 per Source 1 entity, singletons included). On test we use the fold-0 model of each stage, which keeps the run inside one Kaggle session.

## 6. Experiments and results

We first built the whole pipeline on a development sample: every training entity in Arizona, Oregon, Bihar and Telangana/Andhra Pradesh, their matches, and the unmatched records mentioning those states (183,930 Source 1 and 852,245 S2/S3 records). We sampled by region because a random sample loses most of the decoys and makes the problem look easier than it is. On this sample, stage 1 alone reached F0.5 = 0.9805 and adding stage 2 brought it to 0.9840. Dropping candidates under 30% of the best score cut the pairs from 8.09M to 3.30M while recall moved from 0.98858 to 0.98849.

Full-data runs, all with the same training/validation split (66,469 validation entities):

| Version | Main changes | Blocking recall | Validation F0.5 (threshold) | Public F0.5 |
|---|---|---|---|---|
| V3 | first full version: top-10 candidates, 55 features, 300-tree models | 0.9712 | 0.97767 (0.80) | 0.966 |
| V5 (submitted) | top-15, one-sided word features, per-source caps, bigger models, more training rows | 0.9752 | 0.97955 (0.85) | 0.970 |
| V7 | top-20, V5 features plus record-frequency counts, 300-tree models | 0.9781 | 0.97938 (0.70) | 0.959 at 0.70, 0.961 at 0.80 |

Two things stood out. More candidates raised recall, but V7 did not beat V5 in validation and did worse on the public leaderboard. And on test a higher threshold helped: V7 scored better at 0.80 than at 0.70, which fits the test set having more decoys per entity than training. We submitted V5 because it was best both in validation and on the public leaderboard, and its threshold was chosen in validation, not on the leaderboard.

On the test set V5 assigns 5,740,625 of the 9,969,589 S2/S3 records, and 93.8% of Source 1 entities get at least one match (France 94.2%, India 93.5%, US 94.0%).

The V5 run took 23,421 s (about 6.5 hours) on a Kaggle CPU session with 4 vCPUs and 31 GB RAM. The slowest parts were the test features (64 min) and test prediction (68 min for stage 1, 72 min for stage 2).

Memory was our main practical problem. Our first full run trained on 30% of the entities; because every record keeps all its candidates, that selected 57.5M pairs and ran out of memory, which is how we arrived at 3% with features on disk. During V5 a feature worker still ran out of memory, so before the submitted run we changed three things in the feature code: the idf weighting in the overlap features became a column-wise multiplication instead of a product with a sparse diagonal matrix, feature chunks went from 100,000 to 40,000 pairs, and memory is freed between batches. None of these changes the computed values.

## 7. Limitations

- 2.5% of the true training pairs never reach the model because blocking misses them.
- Only 3% of the training entities are used for training, since the full candidate set does not fit in one session.
- The threshold is tuned on training data, which has fewer decoys per entity than test.
- France has no labels, so neither its rules nor its threshold could be checked.

## 8. Fair play and licences

Only the provided TSV files are used: no external data, APIs, geocoding or business registries. The state, region, city-alias, street and legal-suffix tables are fixed normalisation rules written in the code and do not identify any business. The transliteration map and the per-source caps are learned from the training labels. No pretrained model is used; the models are gradient-boosted trees trained from scratch (2 stages x 2 folds x 450 trees, at most 127 leaves each). All libraries (pandas, numpy, scipy, scikit-learn, joblib) are BSD-3-Clause.

Seeds are fixed (random_state 42, sampling seed 0, hash-based splits). On a small slice of the data we checked that src/run_pipeline.py gives byte-identical output files to the notebook we ran on Kaggle.

## 9. Package contents

```
output/matching_results.tsv        our V5 leaderboard upload
output/candidate_pairs.tsv         candidates scored by the models in the same run
code/business_entity_resolution/
    src/normalize.py               name and address normalisation
    src/pipeline.py                blocking, features, models, assignment, output
    src/run_pipeline.py            command-line entry point
    src/kaggle_run_V5.ipynb        the notebook we ran on Kaggle, with its log
    README.md
    requirements.txt
Documentation_template.md          this file
```
