# -*- coding: UTF-8 -*-
"""
Process MovieLens-1M raw ratings into ReChorus General (TopK) format.
Protocol: implicit feedback (all ratings treated as interactions), 5-core
filtering, leave-one-out by timestamp (last = test, second-last = dev, rest =
train), 99 random unobserved negatives per dev/test instance, compact id
renumbering starting from 1.

Output: <ReChorus>/data/MovieLens_1M/{train,dev,test}.csv
  train.csv: user_id \t item_id \t time
  dev/test.csv: user_id \t item_id \t time \t neg_items (python list string)
"""
import os
import sys
import random
import numpy as np
import pandas as pd

RAW = os.environ.get('ML1M_RAW',
                     os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
                         os.path.abspath(__file__)))), 'data_raw', 'ml-1m', 'ratings.dat'))
HERE_ = os.path.dirname(os.path.abspath(__file__))
_DELIV = os.path.dirname(os.path.dirname(HERE_))
_PROJ = os.path.dirname(_DELIV)
def _default_out():
    for name in ('ReChorus', 'ReChorus-master', 'ReChorus-master-main', 'ReChorus-2.0'):
        d = os.path.join(_PROJ, name, 'data', 'MovieLens_1M')
        if os.path.isdir(os.path.dirname(d)):
            return d
    return os.path.join(_PROJ, 'ReChorus', 'data', 'MovieLens_1M')
OUT = os.environ.get('ML1M_OUT', _default_out())
SEED = 2026
NEG = 99
MIN_UC, MIN_IC = 5, 5

random.seed(SEED)
np.random.seed(SEED)


def main():
    df = pd.read_csv(RAW, sep='::', header=None,
                     names=['user_id', 'item_id', 'rating', 'time'],
                     engine='python')
    # implicit feedback: keep every interaction
    df = df[['user_id', 'item_id', 'time']]

    # 5-core filtering, iterate until stable
    for _ in range(20):
        u_cnt = df.groupby('user_id').size()
        i_cnt = df.groupby('item_id').size()
        df = df[df['user_id'].isin(u_cnt[u_cnt >= MIN_UC].index)]
        df = df[df['item_id'].isin(i_cnt[i_cnt >= MIN_IC].index)]
        if (u_cnt >= MIN_UC).all() and (i_cnt >= MIN_IC).all():
            break

    # compact renumbering
    u_map = {u: i + 1 for i, u in enumerate(sorted(df['user_id'].unique()))}
    i_map = {i: j + 1 for j, i in enumerate(sorted(df['item_id'].unique()))}
    df['user_id'] = df['user_id'].map(u_map)
    df['item_id'] = df['item_id'].map(i_map)
    n_users, n_items = len(u_map), len(i_map)
    print(f'After 5-core: users={n_users}, items={n_items}, interactions={len(df)}')

    # leave-one-out by timestamp
    df = df.sort_values(['user_id', 'time']).reset_index(drop=True)
    train_rows, dev_rows, test_rows = [], [], []
    all_items = set(range(1, n_items + 1))
    for u, g in df.groupby('user_id', sort=True):
        items = g['item_id'].tolist()
        times = g['time'].tolist()
        clicked = set(items)
        # last -> test, second-last -> dev, rest -> train
        for k in range(len(items) - 2):
            train_rows.append((u, items[k], times[k]))
        dev_item, test_item = items[-2], items[-1]
        dev_t, test_t = times[-2], times[-1]
        # negatives: unobserved items
        unobserved = list(all_items - clicked)
        neg_dev = random.sample(unobserved, NEG)
        neg_test = random.sample(unobserved, NEG)
        dev_rows.append((u, dev_item, dev_t, neg_dev))
        test_rows.append((u, test_item, test_t, neg_test))

    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(train_rows, columns=['user_id', 'item_id', 'time']).to_csv(
        os.path.join(OUT, 'train.csv'), sep='\t', index=False)
    pd.DataFrame(dev_rows, columns=['user_id', 'item_id', 'time', 'neg_items']).to_csv(
        os.path.join(OUT, 'dev.csv'), sep='\t', index=False)
    pd.DataFrame(test_rows, columns=['user_id', 'item_id', 'time', 'neg_items']).to_csv(
        os.path.join(OUT, 'test.csv'), sep='\t', index=False)
    print(f'Wrote {OUT}: train={len(train_rows)} dev={len(dev_rows)} test={len(test_rows)}')


if __name__ == '__main__':
    main()
