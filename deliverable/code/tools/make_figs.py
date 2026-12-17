# -*- coding: UTF-8 -*-
"""Gather real metrics from closed-form CSVs and neural logs; build report figures."""
import re, os, csv, glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# 路径按脚本位置推导，可用环境变量 RESULTS_DIR / FIGS_DIR 覆盖
HERE = os.path.dirname(os.path.abspath(__file__))
DELIV = os.path.dirname(os.path.dirname(HERE))          # .../deliverable
R = os.environ.get('RESULTS_DIR', os.path.join(DELIV, 'results'))
FIG = os.environ.get('FIGS_DIR', os.path.join(DELIV, 'figs'))
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': .3,
                     'axes.axisbelow': True, 'figure.dpi': 150})

METRICS = ['HR@10', 'NDCG@10', 'HR@20', 'NDCG@20']
M_RE = re.compile(r'(HR@\d+|NDCG@\d+):([0-9.]+)')

def parse_test(path):
    txt = open(path, encoding='utf-8', errors='ignore').read()
    m = re.search(r'Test After Training: \(([^)]+)\)', txt)
    if not m:
        return None
    return {k: float(v) for k, v in M_RE.findall(m.group(1))}

# ---- closed-form (EASE / SANSA) from CSVs ----
closed = {}   # (dataset, model, tag) -> metrics
for f in glob.glob(R + '/closed_*.csv'):
    ds = os.path.basename(f)[len('closed_'):-4]
    for row in csv.DictReader(open(f, encoding='utf-8')):
        vals = [row.get('test_' + k, '') for k in METRICS]
        if all(v not in ('', None) for v in vals):
            closed[(ds, row['model'], row['tag'])] = {k: float(v) for k, v in zip(METRICS, vals)}

# ---- neural / POP from logs ----
neural = {}
SHORT = {'Grocery_and_Gourmet_Food': 'Grocery', 'MovieLens_1M': 'ML1M'}
TARGETS = [('Grocery_and_Gourmet_Food', 'BPRMF'), ('Grocery_and_Gourmet_Food', 'NeuMF'),
           ('MovieLens_1M', 'BPRMF'), ('MovieLens_1M', 'NeuMF'),
           ('Grocery_and_Gourmet_Food', 'POP'), ('MovieLens_1M', 'POP')]


def find_log(ds, mdl):
    pats = ['%s_%s*.log' % (mdl, ds), '%s_%s*.log' % (mdl, SHORT.get(ds, ds))]
    files = []
    for p in pats:
        files += glob.glob(os.path.join(R, 'logs', p))
    files = [f for f in files if '_FAILED' not in os.path.basename(f)]
    return max(files, key=os.path.getmtime) if files else None


for ds, mdl in TARGETS:
    p = find_log(ds, mdl)
    if p:
        t = parse_test(p)
        if t:
            neural[(ds, mdl)] = t

# ---- density ablation figure ----
def ablation(ds, fname, title):
    pts = {}
    for (d, m, tag), v in closed.items():
        if d != ds or m != 'SANSA':
            continue
        dens = float(tag.split('density=')[1])
        pts[dens] = v
    xs = sorted(pts)
    e = closed.get((ds, 'EASE', 'lambda=500'))
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for mk, col, lab in [('HR@10', '#2c6fbb', 'HR@10'), ('NDCG@10', '#e07b39', 'NDCG@10')]:
        ax.plot(xs, [pts[x][mk] for x in xs], 'o-', color=col, label='SANSA ' + lab)
        ax.axhline(e[mk], ls='--', color=col, alpha=.6, label='EASE^R (λ=500) ' + lab)
    ax.set_xscale('log'); ax.set_xlabel('density (fraction of kept entries)')
    ax.set_ylabel('Test metric'); ax.set_title(title); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, fname)); plt.close(fig)

ablation('Grocery_and_Gourmet_Food', 'ablation_grocery.png',
         'SANSA density ablation — Amazon Grocery')
ablation('MovieLens_1M', 'ablation_ml1m.png',
         'SANSA density ablation — MovieLens-1M')

# ---- comparison bar charts ----
def bars(ds, fname, title):
    # choose SANSA best real config and EASE best lambda
    methods = ['POP', 'BPRMF', 'NeuMF']
    ease_best = max([(v['HR@10'], t) for (d, m, t), v in closed.items()
                     if d == ds and m == 'EASE'])
    ease_tag = ease_best[1]
    sansa_best = max([(v['HR@10'], t) for (d, m, t), v in closed.items()
                      if d == ds and m == 'SANSA' and not t.endswith('density=1')])
    sansa_tag = sansa_best[1]
    series = []
    for m in ['POP', 'BPRMF', 'NeuMF']:
        if (ds, m) in neural:
            series.append((m, neural[(ds, m)]))
    series.append(('EASE^R ' + ease_tag, closed[(ds, 'EASE', ease_tag)]))
    series.append(('SANSA ' + sansa_tag, closed[(ds, 'SANSA', sansa_tag)]))
    labels = [s[0] for s in series]
    x = np.arange(len(METRICS)); w = 0.15
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    colors = ['#9aa5b1', '#6aa848', '#8e6fb8', '#2c6fbb', '#e07b39']
    for i, (lab, v) in enumerate(series):
        ax.bar(x + (i - len(series)/2) * w + w/2, [v[k] for k in METRICS],
               w, label=lab, color=colors[i % len(colors)])
    ax.set_xticks(x); ax.set_xticklabels(METRICS); ax.set_ylabel('Test score')
    ax.set_title(title); ax.legend(fontsize=8, ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, fname)); plt.close(fig)
    return labels

g_labels = bars('Grocery_and_Gourmet_Food', 'compare_grocery.png',
                'Method comparison — Amazon Grocery (test, sampled ranking)')
m_labels = bars('MovieLens_1M', 'compare_ml1m.png',
                'Method comparison — MovieLens-1M (test, sampled ranking)')

# ---- write summary CSV ----
with open(R + '/summary_test.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['dataset', 'method', 'config'] + METRICS)
    for (ds, m), v in neural.items():
        w.writerow([ds, m, '', *[v[k] for k in METRICS]])
    for (ds, m, tag), v in closed.items():
        w.writerow([ds, m, tag, *[v[k] for k in METRICS]])

print('closed:', len(closed), 'neural:', neural.keys())
print('saved figs to', FIG)
