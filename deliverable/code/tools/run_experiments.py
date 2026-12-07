# -*- coding: UTF-8 -*-
"""
Experiment driver: run ReChorus models on Grocery / MovieLens_1M, parse dev/test
metrics, append to results/results.csv.

Usage:
  python tools/run_experiments.py --models EASE SANSA BPRMF NeuMF POP \
      --datasets Grocery_and_Gourmet_Food MovieLens_1M
"""
import argparse
import os
import re
import subprocess
import sys
import time

ROOT = '/home/user/.doubao/agent_mode/workspace/ReChorus/src'
PYTHON = '/home/user/.doubao/agent_mode/workspace/venv/bin/python'
OUT = '/home/user/.doubao/agent_mode/workspace/results/results.csv'

# per-model extra flags (closed-form hyperparameter grids handled separately)
EXTRA = {
    'POP': [],
    'EASE': ['--reg_lambda', '20.0'],
    'SANSA': ['--reg_lambda', '20.0', '--density', '0.005',
              '--umr_scans', '1', '--finetune_steps', '5'],
    'BPRMF': ['--emb_size', '64', '--lr', '1e-3', '--l2', '1e-6',
              '--epoch', '200', '--early_stop', '10'],
    'NeuMF': ['--emb_size', '64', '--layers', '[64]', '--lr', '5e-4',
              '--l2', '1e-7', '--dropout', '0.2',
              '--epoch', '200', '--early_stop', '10'],
}

METRIC_RE = re.compile(r'(HR@\d+|NDCG@\d+):([0-9.]+)')


def parse_block(text, label):
    """Return dict of metrics from a 'Dev/Test After Training: (...)' line."""
    m = re.search(label + r' After Training: \(([^)]+)\)', text)
    if not m:
        return {}
    return {k: float(v) for k, v in METRIC_RE.findall(m.group(1))}


def run_one(model, dataset, extra, tag):
    cmd = [PYTHON, 'main.py', '--model_name', model,
           '--dataset', dataset, '--path', '../data/',
           '--topk', '10,20', '--metric', 'NDCG,HR',
           '--num_workers', '0'] + extra
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=3600)
    dt = time.time() - t0
    out = proc.stdout + '\n' + proc.stderr
    dev = parse_block(out, 'Dev')
    test = parse_block(out, 'Test')
    row = {'model': model, 'dataset': dataset, 'tag': tag,
           'time_s': round(dt, 1), 'exit': proc.returncode}
    for k, v in dev.items():
        row['dev_' + k] = v
    for k, v in test.items():
        row['test_' + k] = v
    return row, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=list(EXTRA))
    ap.add_argument('--datasets', nargs='+',
                   default=['Grocery_and_Gourmet_Food', 'MovieLens_1M'])
    ap.add_argument('--logdir', default='/home/user/.doubao/agent_mode/workspace/results/logs')
    args = ap.parse_args()
    os.makedirs(args.logdir, exist_ok=True)

    rows = []
    for dataset in args.datasets:
        for model in args.models:
            extra = EXTRA[model]
            tag = ' '.join(extra)
            print('=== %s / %s ===' % (model, dataset), flush=True)
            row, out = run_one(model, dataset, extra, tag)
            with open(os.path.join(args.logdir, '%s_%s.log' % (model, dataset)), 'w') as f:
                f.write(out)
            rows.append(row)
            print(row, flush=True)

    import csv
    keys = sorted({k for r in rows for k in r})
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print('Saved', OUT)


if __name__ == '__main__':
    main()
