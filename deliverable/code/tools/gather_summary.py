# -*- coding: UTF-8 -*-
"""Build final summary table (dev best + test + wall time) from logs and CSVs."""
import re, os, csv, glob

# 路径按脚本位置推导，可用环境变量 RESULTS_DIR 覆盖
HERE = os.path.dirname(os.path.abspath(__file__))
DELIV = os.path.dirname(os.path.dirname(HERE))          # .../deliverable
R = os.environ.get('RESULTS_DIR', os.path.join(DELIV, 'results'))
M_RE = re.compile(r'(HR@\d+|NDCG@\d+):([0-9.]+)')

def parse_neural(path):
    txt = open(path, encoding='utf-8', errors='ignore').read()
    best = re.search(r'Best Iter\(dev\)=\s*(\d+)\s+dev=\(([^)]+)\)\s+\[([0-9.]+) s\]', txt)
    test = re.search(r'Test After Training: \(([^)]+)\)', txt)
    out = {}
    if best:
        out['best_iter'] = best.group(1)
        out['time_s'] = round(float(best.group(3)), 1)
        out.update({'dev_' + k: float(v) for k, v in M_RE.findall(best.group(2))})
    if test:
        out.update({'test_' + k: float(v) for k, v in M_RE.findall(test.group(1))})
    return out

rows = []
# closed form
for f in glob.glob(R + '/closed_*.csv'):
    ds = os.path.basename(f)[len('closed_'):-4]
    for r in csv.DictReader(open(f, encoding='utf-8')):
        rows.append({'dataset': ds, 'method': r['model'], 'config': r['tag'],
                     'best_iter': '-', 'time_s': r.get('time_s', ''),
                     'dev_HR@10': r.get('dev_HR@10', ''), 'dev_NDCG@10': r.get('dev_NDCG@10', ''),
                     'test_HR@10': r.get('test_HR@10', ''), 'test_NDCG@10': r.get('test_NDCG@10', ''),
                     'test_HR@20': r.get('test_HR@20', ''), 'test_NDCG@20': r.get('test_NDCG@20', '')})

TARGETS = [('Grocery_and_Gourmet_Food', 'BPRMF', 'emb64 lr1e-3 l2 1e-6'),
           ('Grocery_and_Gourmet_Food', 'NeuMF', 'emb64 layers[64] lr5e-4'),
           ('MovieLens_1M', 'BPRMF', 'emb64 lr1e-3 l2 1e-6'),
           ('MovieLens_1M', 'NeuMF', 'emb64 layers[64] lr5e-4'),
           ('Grocery_and_Gourmet_Food', 'POP', '-'),
           ('MovieLens_1M', 'POP', '-')]

SHORT = {'Grocery_and_Gourmet_Food': 'Grocery', 'MovieLens_1M': 'ML1M'}


def find_log(ds, mdl):
    """Locate the newest non-failed log for a (dataset, model) pair."""
    pats = ['%s_%s*.log' % (mdl, ds), '%s_%s*.log' % (mdl, SHORT.get(ds, ds))]
    files = []
    for p in pats:
        files += glob.glob(os.path.join(R, 'logs', p))
    files = [f for f in files if '_FAILED' not in os.path.basename(f)]
    return max(files, key=os.path.getmtime) if files else None


for ds, mdl, cfg in TARGETS:
    p = find_log(ds, mdl)
    if p:
        d = parse_neural(p)
        if d:
            rows.append({'dataset': ds, 'method': mdl, 'config': cfg, **d})

cols = ['dataset', 'method', 'config', 'best_iter', 'time_s',
        'dev_HR@10', 'dev_NDCG@10', 'test_HR@10', 'test_NDCG@10',
        'test_HR@20', 'test_NDCG@20']
with open(R + '/summary_final.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader(); w.writerows(rows)
for r in rows:
    print(r['dataset'], r['method'], r['config'], '| test',
          r.get('test_HR@10'), r.get('test_NDCG@10'), r.get('test_HR@20'), r.get('test_NDCG@20'))
