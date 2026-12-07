# -*- coding: UTF-8 -*-
"""Grid-search closed-form models (EASE, SANSA) on a dataset; log dev/test."""
import re, subprocess, time, csv, os, sys

ROOT = '/home/user/.doubao/agent_mode/workspace/ReChorus/src'
PY = '/home/user/.doubao/agent_mode/workspace/venv/bin/python'
OUTDIR = '/home/user/.doubao/agent_mode/workspace/results'
DATASET = sys.argv[1] if len(sys.argv) > 1 else 'Grocery_and_Gourmet_Food'

M_RE = re.compile(r'(HR@\d+|NDCG@\d+):([0-9.]+)')

def parse(text, label):
    m = re.search(label + r'\s+After Training: \(([^)]+)\)', text)
    return {k: float(v) for k, v in M_RE.findall(m.group(1))} if m else {}

def run(model, extra, tag):
    cmd = [PY, 'main.py', '--model_name', model, '--train', '0',
           '--dataset', DATASET, '--path', '../data/',
           '--topk', '10,20', '--metric', 'NDCG,HR', '--num_workers', '0'] + extra
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=3600)
    dt = time.time() - t0
    out = p.stdout + '\n' + p.stderr
    dev, test = parse(out, 'Dev'), parse(out, 'Test')
    row = {'model': model, 'dataset': DATASET, 'tag': tag,
           'time_s': round(dt, 1), 'exit': p.returncode}
    row.update({'dev_' + k: v for k, v in dev.items()})
    row.update({'test_' + k: v for k, v in test.items()})
    os.makedirs(OUTDIR + '/logs', exist_ok=True)
    with open(OUTDIR + '/logs/%s_%s.log' % (model, tag.replace(' ', '_').replace('=','')), 'w') as f:
        f.write(out)
    return row

combos = []
for lam in [100, 500, 1000]:
    combos.append(('EASE', ['--reg_lambda', str(float(lam))], 'lambda=%g' % lam))
for dens in [0.001, 0.005, 0.02, 0.1, 1.0]:
    combos.append(('SANSA', ['--reg_lambda', '500.0', '--density', str(dens)],
                   'lambda=500_density=%g' % dens))

rows = []
for model, extra, tag in combos:
    print('=== %s %s ===' % (model, tag), flush=True)
    r = run(model, extra, tag)
    rows.append(r)
    print(r, flush=True)

keys = sorted({k for r in rows for k in r})
with open(OUTDIR + '/closed_%s.csv' % DATASET, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader(); w.writerows(rows)
print('saved', OUTDIR + '/closed_%s.csv' % DATASET)
