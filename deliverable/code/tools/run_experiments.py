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

# 路径按脚本位置推导，可用环境变量覆盖
HERE = os.path.dirname(os.path.abspath(__file__))
DELIV = os.path.dirname(os.path.dirname(HERE))          # .../deliverable
_PROJ = os.path.dirname(DELIV)                          # 项目根目录
def _default_src():
    for name in ('ReChorus', 'ReChorus-master', 'ReChorus-master-main', 'ReChorus-2.0'):
        cand = os.path.join(_PROJ, name, 'src')
        if os.path.isdir(cand):
            return cand
    return os.path.join(_PROJ, 'ReChorus', 'src')
ROOT = os.environ.get('RECHORUS_SRC', _default_src())
PYTHON = os.environ.get('PYTHON', sys.executable)
ENV = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
OUT = os.path.join(DELIV, 'results', 'results.csv')

# per-model extra flags (closed-form hyperparameter grids handled separately)
EXTRA = {
    'POP': [],
    'EASE': ['--reg_lambda', '20.0'],
    'SANSA': ['--reg_lambda', '500.0', '--density', '0.02'],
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
           '--num_workers', '0']
    if model == 'POP':
        cmd += ['--train', '0']
    cmd += extra
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                          encoding='utf-8', errors='replace', env=ENV, timeout=3600)
    dt = time.time() - t0
    out = (proc.stdout or '') + '\n' + (proc.stderr or '')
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
    ap.add_argument('--logdir', default=os.path.join(DELIV, 'results', 'logs'))
    args = ap.parse_args()
    os.makedirs(args.logdir, exist_ok=True)

    rows = []
    for dataset in args.datasets:
        for model in args.models:
            extra = EXTRA[model]
            tag = ' '.join(extra)
            print('=== %s / %s ===' % (model, dataset), flush=True)
            row, out = run_one(model, dataset, extra, tag)
            ok = row['exit'] == 0 and 'test_HR@10' in row
            fn = '%s_%s%s.log' % (model, dataset, '' if ok else '_FAILED')
            with open(os.path.join(args.logdir, fn), 'w', encoding='utf-8') as f:
                f.write(out)
            rows.append(row)
            print(row, flush=True)

    good = [r for r in rows if r['exit'] == 0 and 'test_HR@10' in r]
    if not good:
        print('全部运行失败，未覆盖 results.csv；详见 logs/*_FAILED.log')
        sys.exit(1)

    import csv
    keys = sorted({k for r in good for k in r})
    with open(OUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(good)
    print('Saved', OUT)


if __name__ == '__main__':
    main()
