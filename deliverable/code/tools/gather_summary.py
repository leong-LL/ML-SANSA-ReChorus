# -*- coding: UTF-8 -*-
"""Build final summary table (dev best + test + wall time) from logs and CSVs."""
import re, os, csv, glob

R = '/home/user/.doubao/agent_mode/workspace/results'
M_RE = re.compile(r'(HR@\d+|NDCG@\d+):([0-9.]+)')

def parse_neural(path):
    txt = open(path, errors='ignore').read()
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
    for r in csv.DictReader(open(f)):
        rows.append({'dataset': ds, 'method': r['model'], 'config': r['tag'],
                     'best_iter': '-', 'time_s': r['time_s'],
                     'dev_HR@10': r['dev_HR@10'], 'dev_NDCG@10': r['dev_NDCG@10'],
                     'test_HR@10': r['test_HR@10'], 'test_NDCG@10': r['test_NDCG@10'],
                     'test_HR@20': r['test_HR@20'], 'test_NDCG@20': r['test_NDCG@20']})

logmap = {'BPRMF_Grocery.log': ('Grocery_and_Gourmet_Food', 'BPRMF', 'emb64 lr1e-3 l2 1e-6'),
          'NeuMF_Grocery.log': ('Grocery_and_Gourmet_Food', 'NeuMF', 'emb64 layers[64] lr5e-4'),
          'BPRMF_ML1M.log': ('MovieLens_1M', 'BPRMF', 'emb64 lr1e-3 l2 1e-6'),
          'NeuMF_ML1M.log': ('MovieLens_1M', 'NeuMF', 'emb64 layers[64] lr5e-4'),
          'POP_Grocery_and_Gourmet_Food.log': ('Grocery_and_Gourmet_Food', 'POP', '-'),
          'POP_MovieLens_1M.log': ('MovieLens_1M', 'POP', '-')}
for fn, (ds, mdl, cfg) in logmap.items():
    p = os.path.join(R, 'logs', fn)
    if os.path.exists(p):
        d = parse_neural(p)
        if d:
            rows.append({'dataset': ds, 'method': mdl, 'config': cfg, **d})

cols = ['dataset', 'method', 'config', 'best_iter', 'time_s',
        'dev_HR@10', 'dev_NDCG@10', 'test_HR@10', 'test_NDCG@10',
        'test_HR@20', 'test_NDCG@20']
with open(R + '/summary_final.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader(); w.writerows(rows)
for r in rows:
    print(r['dataset'], r['method'], r['config'], '| test',
          r.get('test_HR@10'), r.get('test_NDCG@10'), r.get('test_HR@20'), r.get('test_NDCG@20'))
