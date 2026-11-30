# Business Entity Resolution, V5

This folder rebuilds our two submitted files (output/matching_results.tsv and output/candidate_pairs.tsv)
from the challenge data. The method is described in Documentation_template.md.

## Files

```
src/normalize.py         name and address normalisation
src/pipeline.py          blocking, features, models, assignment, output
src/run_pipeline.py      command-line entry point
src/kaggle_run_V5.ipynb  the notebook we ran on Kaggle for the submission, with its log
requirements.txt
```

## Setup

Python 3.12, CPU only, no internet needed. We ran it on a Kaggle CPU session (4 vCPUs, 31 GB RAM);
it took about 6.5 hours. Keep about 15 GB free on disk for the temporary feature files.

```
pip install -r requirements.txt
```

The data folder should look like this:

```
dataset/
  train/train_source1.tsv  train_source2.tsv  train_source3.tsv  train_ground_truth.tsv
  test/test_source1.tsv    test_source2.tsv   test_source3.tsv
```

## Run

From code/business_entity_resolution/:

```
python src/run_pipeline.py --data-dir /path/to/dataset --out-dir output --work-dir work --tmp-dir /tmp
```

The defaults are the settings of our submitted run (15 candidates per record, 3% of the training
entities for model rows, all CPU cores). The threshold (0.85) and the per-source caps (5 for Source 2,
6 for Source 3) are learned during the run. Seeds are fixed, so a rerun gives the same files.

Output:

- output/matching_results.tsv and output/candidate_pairs.tsv: the two submitted files
- output/variants/: the matches at other thresholds (0.80 to 0.95), kept for analysis only, not submitted
- work/: trained models, threshold, caps, transliteration map, and the test probabilities

The log prints the blocking recall, the validation F0.5 for each threshold, and CHECK: PASS at the end.

Other options: --n-jobs (use 2 if memory is tight), --topk, --train-s1-frac, --thr-france (not used in
the submission), --skip-train (reuse the models in --work-dir and only predict the test set).

## Format check

With the validator from the challenge's student_resource folder:

```
python3 utils/validate_submission.py --matching output/matching_results.tsv \
    --candidate output/candidate_pairs.tsv --test-dir dataset/test
```
