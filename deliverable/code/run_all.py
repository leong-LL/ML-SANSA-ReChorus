# -*- coding: UTF-8 -*-
"""一键复现入口：依次运行闭式模型网格、神经模型训练、结果汇总与作图。

    python code/run_all.py [--skip-neural] [--skip-gather] [--datasets ...]
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DELIV = os.path.dirname(HERE)
TOOLS = os.path.join(HERE, 'tools')
SANSA_ROOT = os.path.dirname(DELIV)


def _default_src():
    for name in ('ReChorus', 'ReChorus-master', 'ReChorus-master-main', 'ReChorus-2.0'):
        p = os.path.join(SANSA_ROOT, name, 'src')
        if os.path.isdir(p):
            return p
    return ''


ROOT = os.environ.get('RECHORUS_SRC', _default_src())
PY = os.environ.get('PYTHON', sys.executable)
ENV = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')


def run(script, args=None, title=''):
    path = os.path.join(TOOLS, script)
    if not os.path.exists(path):
        print('[skip] 未找到 %s' % path)
        return False
    print('\n' + '=' * 70)
    print('>>> %s' % (title or script))
    print('=' * 70, flush=True)
    rc = subprocess.call([PY, path] + (args or []), env=ENV)
    if rc != 0:
        print('[warn] %s 退出码 %d' % (script, rc))
    return rc == 0


def has_ml1m():
    if not ROOT:
        return False
    return os.path.exists(os.path.join(os.path.dirname(ROOT), 'data',
                                       'MovieLens_1M', 'train.csv'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+',
                    default=['Grocery_and_Gourmet_Food', 'MovieLens_1M'])
    ap.add_argument('--skip-neural', action='store_true')
    ap.add_argument('--skip-gather', action='store_true')
    args = ap.parse_args()

    print('RECHORUS_SRC = %s' % (ROOT or '未找到'))
    print('PYTHON       = %s' % PY)

    # 闭式模型网格（EASE / SANSA）
    for ds in args.datasets:
        if ds == 'MovieLens_1M' and not has_ml1m():
            print('\n[skip] MovieLens_1M: data/MovieLens_1M/train.csv not found')
            continue
        run('grid_closed.py', [ds], '闭式模型网格：%s' % ds)

    # 神经模型训练（BPRMF / NeuMF）
    if args.skip_neural:
        print('\n[skip] 神经模型训练')
    else:
        run('run_experiments.py', ['--datasets'] + args.datasets, '神经模型训练')

    # 汇总与作图
    if args.skip_gather:
        print('\n[skip] 汇总与作图')
    else:
        run('gather_summary.py', [], '汇总结果表')
        run('make_figs.py', [], '生成报告插图')

    print('\ndone.')


if __name__ == '__main__':
    main()
