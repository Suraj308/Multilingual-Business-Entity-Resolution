# Amazon ML Challenge: Business Entity Resolution

Team project for matching business records across three sources. Each Source 2 or Source 3 record is matched to one Source 1 entity or left unmatched.

## Approach

1. Normalize names and addresses, including Indic-script transliteration, aliases, legal suffixes, typos, and country-specific address formats. Website-like strings embedded in `business_name` are extracted into an auxiliary feature.
2. Generate candidate matches with IDF-weighted CRC32 blocking keys from names, extracted website text, addresses, and numbers.
3. Score each candidate with a first HistGradientBoosting model using 63 pairwise features.
4. Rescore with a second HistGradientBoosting model using 13 features about candidate competition.
5. Assign the best candidate above the selected threshold, subject to per-source match caps.

See [METHODOLOGY.md](METHODOLOGY.md) for design and experiment details.

## Recorded results

- Training candidate pairs: 83,788,594
- Training blocking recall: 97.52%
- Out-of-fold macro F0.5: 0.97955 at threshold 0.85
- Test candidate pairs: 83,894,741
- Test records assigned: 5,740,625 (test labels were unavailable)

Official public leaderboard F0.5: 0.967.

## Run

The challenge TSV data is not included. Place it in this structure:

```text
dataset/
  train/train_source1.tsv
  train/train_source2.tsv
  train/train_source3.tsv
  train/train_ground_truth.tsv
  test/test_source1.tsv
  test/test_source2.tsv
  test/test_source3.tsv
```

Install the pinned packages, then run from `code/business_entity_resolution/`:

```powershell
pip install -r requirements.txt
python src/run_pipeline.py --data-dir ../../dataset --out-dir ../../output --work-dir ../../work --tmp-dir $env:TEMP
```

The full run is resource intensive. The recorded Kaggle run used 4 vCPUs and 31 GB RAM and took about 6.5 hours. Generated data, models, temporary feature matrices, and predictions are excluded from Git.

## Package contents

- `code/business_entity_resolution/src/`: pipeline, normalization, runner, and notebook
- `code/business_entity_resolution/requirements.txt`: pinned Python dependencies
- `METHODOLOGY.md`: detailed method, experiments, limitations, and run notes

No challenge data or prediction files are included. The notebook outputs were cleared for repository sharing; its code is retained. No project-code license was supplied in the source package.