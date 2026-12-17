# -*- coding: UTF-8 -*-
"""Grid-search closed-form models (EASE, SANSA) on a dataset; log dev/test."""
import re, subprocess, time, csv, os, sys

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
PY = os.environ.get('PYTHON', sys.executable)
ENV = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
OUTDIR = os.path.join(DELIV, 'results')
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
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding='utf-8', errors='replace', env=ENV, timeout=3600)
    dt = time.time() - t0
    out = (p.stdout or '') + '\n' + (p.stderr or '')
    dev, test = parse(out, 'Dev'), parse(out, 'Test')
    row = {'model': model, 'dataset': DATASET, 'tag': tag,
           'time_s': round(dt, 1), 'exit': p.returncode}
    row.update({'dev_' + k: v for k, v in dev.items()})
    row.update({'test_' + k: v for k, v in test.items()})
    os.makedirs(OUTDIR + '/logs', exist_ok=True)
    name = '%s_%s' % (model, tag.replace(' ', '_').replace('=', ''))
    if not (p.returncode == 0 and test):
        name += '_FAILED'
    with open(OUTDIR + '/logs/%s.log' % name, 'w', encoding='utf-8') as f:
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

good = [r for r in rows if r['exit'] == 0 and 'test_HR@10' in r]
if not good:
    print('全部运行失败，未覆盖 closed_%s.csv；详见 results/logs/*_FAILED.log' % DATASET)
    sys.exit(1)

keys = sorted({k for r in good for k in r})
with open(OUTDIR + '/closed_%s.csv' % DATASET, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader(); w.writerows(good)
print('saved', OUTDIR + '/closed_%s.csv' % DATASET)
