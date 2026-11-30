"""Run the whole pipeline from the command line.

    python src/run_pipeline.py --data-dir dataset --out-dir output --work-dir work"""
import argparse
import os
import sys


def parse_args():
    """Command-line options; each one becomes an ER_* environment variable."""
    p = argparse.ArgumentParser(description='Business entity resolution: train on dataset/train, predict dataset/test.')
    p.add_argument('--data-dir', default='dataset', help='folder that contains train/ and test/')
    p.add_argument('--out-dir', default='output', help='where matching_results.tsv and candidate_pairs.tsv are written')
    p.add_argument('--work-dir', default='work', help='models, threshold, translit dictionary, saved test predictions')
    p.add_argument('--tmp-dir', default='/tmp', help='memory-mapped feature matrices (needs ~10 GB free disk)')
    p.add_argument('--n-jobs', type=int, default=os.cpu_count() or 1)
    p.add_argument('--train-s1-frac', type=float, default=0.03, help='share of train S1 entities used for model rows')
    p.add_argument('--topk', type=int, default=15, help='blocking candidates per Source 2/3 record (submitted run: 15)')
    p.add_argument('--thr-france', type=float, default=None, help='optional separate threshold for France')
    p.add_argument('--skip-train', action='store_true', help='reuse models saved in --work-dir')
    return p.parse_args()


if __name__ == '__main__':
    a = parse_args()
    src_dir = os.path.dirname(os.path.abspath(__file__))
    os.environ.update({'ER_DATA_DIR': a.data_dir, 'ER_OUT_DIR': a.out_dir, 'ER_WORK_DIR': a.work_dir,
                       'ER_TMP_DIR': a.tmp_dir, 'ER_N_JOBS': str(a.n_jobs), 'ER_TRAIN_S1_FRAC': str(a.train_s1_frac),
                       'ER_TOPK': str(a.topk)})
    if a.thr_france is not None:
        os.environ['ER_THR_FRANCE'] = str(a.thr_france)
    os.makedirs(a.tmp_dir, exist_ok=True)
    # worker processes must be able to import pipeline.py and normalize.py
    os.environ['PYTHONPATH'] = src_dir + os.pathsep + os.environ.get('PYTHONPATH', '')
    sys.path.insert(0, src_dir)
    import pipeline
    pipeline.main(skip_train=a.skip_train)
