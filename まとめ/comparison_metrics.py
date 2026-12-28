#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
論文 第3節の手法比較用の指標を、100シード結果（result_seed100）の全項目で計算する。
（依頼: paper/plans/handoff/261216_request_comparison.md）

比べるもの
  1. HDP-HSMM 1シード（多数決なし）
     - 100シードの全ペア（4,950組）の状態系列どうしの ARI / NMI → 項目ごとに平均・標準偏差
  2. HDP-HSMM＋コンセンサス（提案手法: DBSCAN による状態対応付け＋多数決＋平滑化）
     - シードを半分ずつ（50 / 50）の2組にランダムに分け、それぞれ独立にコンセンサス処理
       （eps=0.25, min_samples=round(0.3×組のシード数)）を行い、2本のモード系列（smoothed_state）の ARI / NMI を計算
     - 分け方を変えて N_SPLITS 回繰り返し → 項目ごとに平均・標準偏差

時刻の範囲
  - all     : 全時刻（待機＝状態0 を含む）
  - active  : 計測値がゼロでない時刻だけ（待機以外）。状態0 は計測値ゼロの時刻に固定で割り当てられるので、
              この時刻集合は全シードで同じ（コード中で確認している）

ラベルの扱い（コンセンサス）
  - 待機 -2、DBSCAN のノイズ -1 も、それぞれ1つのラベルとして扱う

ARI / NMI
  - sklearn.metrics.adjusted_rand_score / normalized_mutual_info_score(average_method='arithmetic') と同じ式。
    1シードの全ペアは分割表を一括で作って計算する（sklearn と一致することを --selftest で確認）

出力（--out-dir、既定 まとめ/comparison_metrics/）
  items/FY{年度}_{号地}_{項目}.json  項目ごとの結果（途中から再開できる）
  comparison_items.csv                全項目の表
  comparison_summary.csv              中央値・四分位（全体・年度別）

実行
  cd ~/H/HDP-HSMM_trialver/まとめ
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../hsmm_env/bin/python3 -u comparison_metrics.py --n-jobs 10
"""
import argparse
import importlib.util
import json
import os
import re
import time
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RESULT_ROOT = REPO / 'result_seed100'

EPS = 0.25
MIN_SAMPLES_FRAC = 0.3
N_SPLITS = 20
RNG_SEED = 0

_spec = importlib.util.spec_from_file_location('grid', HERE / 'dbscan_param_grid.py')
grid = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(grid)
rsm = grid.rsm


# ---------------------------------------------------------------- ARI / NMI（分割表から）
def ari_from_contingency(c, n):
    """sklearn.metrics.adjusted_rand_score と同じ式（pair_confusion_matrix 経由）"""
    c = c.astype(np.float64)
    n_c = c.sum(axis=1)
    n_k = c.sum(axis=0)
    sum_sq = (c ** 2).sum()
    tp = sum_sq - n
    fp = (c @ n_k).sum() - sum_sq
    fn = (c.T @ n_c).sum() - sum_sq
    tn = float(n) ** 2 - fp - fn - sum_sq
    if fn == 0 and fp == 0:
        return 1.0
    return 2.0 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))


def nmi_from_contingency(c, n):
    """sklearn.metrics.normalized_mutual_info_score(average_method='arithmetic') と同じ式"""
    c = c.astype(np.float64)
    c = c[c.sum(axis=1) > 0][:, c.sum(axis=0) > 0]
    if c.shape[0] == c.shape[1] == 1 or c.size == 0:
        return 1.0
    pi = c.sum(axis=1)
    pj = c.sum(axis=0)
    nz = c > 0
    nij = c[nz]
    outer = np.outer(pi, pj)[nz]
    mi = np.sum(nij / n * (np.log(nij * n) - np.log(outer)))
    mi = max(mi, 0.0)
    if mi == 0:
        return 0.0
    h1 = -np.sum(pi / n * np.log(pi / n))
    h2 = -np.sum(pj / n * np.log(pj / n))
    norm = max((h1 + h2) / 2.0, np.finfo('float64').eps)
    return float(mi / norm)


def all_pairs_scores(S):
    """S: (時刻 × シード) の整数ラベル行列。全ペアの ARI, NMI の配列を返す"""
    T, m = S.shape
    blocks, offs, ks = [], [0], []
    for j in range(m):
        _, inv = np.unique(S[:, j], return_inverse=True)
        k = inv.max() + 1 if T else 0
        blocks.append(sparse.csr_matrix((np.ones(T), (np.arange(T), inv)), shape=(T, k)))
        ks.append(k)
        offs.append(offs[-1] + k)
    O = sparse.hstack(blocks).tocsc()
    C = (O.T @ O).toarray()
    aris, nmis = [], []
    for i, j in combinations(range(m), 2):
        c = C[offs[i]:offs[i + 1], offs[j]:offs[j + 1]]
        aris.append(ari_from_contingency(c, T))
        nmis.append(nmi_from_contingency(c, T))
    return np.array(aris), np.array(nmis)


# ---------------------------------------------------------------- コンセンサス
def consensus(summaries, sequences, seed_ids, max_t):
    """指定したシードだけでコンセンサス処理（DBSCAN→対応付け→多数決→平滑化）を行い、
    smoothed_state とクラスタ数を返す"""
    summ = {s: summaries[s] for s in seed_ids if s in summaries}
    seqs = {s: sequences[s] for s in seed_ids if s in sequences}
    df_all, X = grid.build_features(summ)
    if X is None:
        corr = {s: {} for s in seqs}
        n_clusters = 0
    else:
        ms = max(2, int(round(MIN_SAMPLES_FRAC * len(summ))))
        labels = DBSCAN(eps=EPS, min_samples=ms).fit_predict(X)
        corr = grid.correspondence_from_labels(df_all, labels, list(seqs.keys()))
        n_clusters = len(set(labels) - {-1})
    v = rsm.run_ensemble_voting(seqs, corr, max_time_index=max_t)
    return v['smoothed_state'].to_numpy(), n_clusters


def summarize(x):
    x = np.asarray(x, dtype=float)
    return (float(np.mean(x)), float(np.std(x))) if len(x) else (np.nan, np.nan)


def process_item(args):
    ts_dir, fy, house, item, out_json = args
    if out_json.exists():
        return 'skip'
    t0 = time.time()
    summaries, sequences = rsm.load_data_from_folder(ts_dir)
    seed_ids = sorted(set(summaries) & set(sequences))
    max_t = max(len(sequences[s]) for s in seed_ids)
    S = np.column_stack([sequences[s]['state'].to_numpy()[:max_t] for s in seed_ids]).astype(int)

    # 待機（状態0）の時刻が全シードで同じであることを確認
    zero = S == 0
    standby_same = bool((zero == zero[:, [0]]).all())
    active = ~zero[:, 0]

    res = {'fy': fy, 'house': house, 'item': item, 'n_seeds': len(seed_ids), 'n_time': int(max_t),
           'n_active_time': int(active.sum()), 'standby_same_all_seeds': standby_same}

    # 1シード: 状態数（待機を除く）
    n_states = [len(set(np.unique(S[:, j])) - {0}) for j in range(S.shape[1])]
    res.update({'seed_states_min': int(min(n_states)), 'seed_states_max': int(max(n_states)),
                'seed_states_median': float(np.median(n_states))})

    # 1シード: 全ペアの ARI / NMI
    for scope, rows in [('all', slice(None)), ('active', active)]:
        Ssub = S[rows]
        if Ssub.shape[0] < 2:
            continue
        a, n = all_pairs_scores(Ssub)
        res[f'single_ari_{scope}_mean'], res[f'single_ari_{scope}_sd'] = summarize(a)
        res[f'single_nmi_{scope}_mean'], res[f'single_nmi_{scope}_sd'] = summarize(n)
    res['n_pairs'] = len(seed_ids) * (len(seed_ids) - 1) // 2

    # コンセンサス（全シード）: クラスタ数・モード数
    full, n_cl = consensus(summaries, sequences, seed_ids, max_t)
    res['consensus_clusters_full'] = int(n_cl)
    res['consensus_modes_in_sequence_full'] = int(len(set(np.unique(full[active])) - {-1, -2}))

    # コンセンサス: 半分ずつに分けた2組の一致度
    rng = np.random.default_rng(RNG_SEED)
    sc = {k: [] for k in ['ari_all', 'nmi_all', 'ari_active', 'nmi_active']}
    half_clusters = []
    for _ in range(N_SPLITS):
        perm = rng.permutation(seed_ids)
        h = len(perm) // 2
        a_seq, ca = consensus(summaries, sequences, sorted(perm[:h]), max_t)
        b_seq, cb = consensus(summaries, sequences, sorted(perm[h:2 * h]), max_t)
        half_clusters += [ca, cb]
        sc['ari_all'].append(adjusted_rand_score(a_seq, b_seq))
        sc['nmi_all'].append(normalized_mutual_info_score(a_seq, b_seq, average_method='arithmetic'))
        if active.sum() >= 2:
            sc['ari_active'].append(adjusted_rand_score(a_seq[active], b_seq[active]))
            sc['nmi_active'].append(normalized_mutual_info_score(a_seq[active], b_seq[active],
                                                                 average_method='arithmetic'))
    for k, v in sc.items():
        m, ar = k.split('_')
        res[f'consensus_{m}_{ar}_mean'], res[f'consensus_{m}_{ar}_sd'] = summarize(v)
    res['consensus_half_clusters_min'] = int(min(half_clusters))
    res['consensus_half_clusters_max'] = int(max(half_clusters))
    res['elapsed_s'] = round(time.time() - t0, 1)

    out_json.write_text(json.dumps(res, ensure_ascii=False))
    return 'done'


def list_items():
    out = []
    for d in sorted(RESULT_ROOT.glob('大林新星和不動産_FY*/*号地/*/nmax_exploration/Nmax20')):
        ts = sorted(p for p in d.iterdir() if p.is_dir())
        if not ts:
            continue
        fy, house, item = re.match(r'.*FY(\d+)/(\d+)号地/([^/]+)/nmax', str(d)).groups()
        out.append((ts[-1], int(fy), house, item))
    return out


def selftest():
    rng = np.random.default_rng(1)
    for _ in range(300):
        T = int(rng.integers(2, 400))
        S = rng.integers(0, int(rng.integers(1, 8)), size=(T, 4))
        a, n = all_pairs_scores(S)
        for p, (i, j) in enumerate(combinations(range(4), 2)):
            assert abs(a[p] - adjusted_rand_score(S[:, i], S[:, j])) < 1e-9, (a[p], i, j)
            assert abs(n[p] - normalized_mutual_info_score(S[:, i], S[:, j])) < 1e-9, (n[p], i, j)
    print('selftest OK（sklearn と一致）')


def build_tables(out_dir):
    rows = [json.loads(p.read_text()) for p in sorted((out_dir / 'items').glob('*.json'))]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'comparison_items.csv', index=False, encoding='utf-8-sig')
    metrics = ['seed_states_min', 'seed_states_max', 'consensus_clusters_full', 'consensus_modes_in_sequence_full',
               'single_ari_all_mean', 'single_ari_active_mean', 'single_nmi_all_mean', 'single_nmi_active_mean',
               'consensus_ari_all_mean', 'consensus_ari_active_mean',
               'consensus_nmi_all_mean', 'consensus_nmi_active_mean']
    out = []
    for name, g in [('全体', df)] + [(f'FY{y}', g) for y, g in df.groupby('fy')]:
        for m in metrics:
            x = g[m].dropna()
            out.append({'group': name, 'metric': m, 'n_items': len(x), 'median': x.median(),
                        'q1': x.quantile(0.25), 'q3': x.quantile(0.75), 'mean': x.mean(), 'min': x.min(), 'max': x.max()})
    pd.DataFrame(out).to_csv(out_dir / 'comparison_summary.csv', index=False, encoding='utf-8-sig')
    print(f'{len(df)} 項目を集計: {out_dir}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-jobs', type=int, default=10)
    ap.add_argument('--out-dir', default=str(HERE / 'comparison_metrics'))
    ap.add_argument('--limit', type=int, default=None, help='試験用: 先頭から N 項目だけ')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--summarize-only', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    out_dir = Path(args.out_dir)
    (out_dir / 'items').mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        items = list_items()
        if args.limit:
            items = items[:args.limit]
        tasks = [(ts, fy, h, it, out_dir / 'items' / f'FY{fy}_{h}_{it}.json') for ts, fy, h, it in items]
        t0 = time.time()
        with Pool(args.n_jobs) as pool:
            for k, r in enumerate(pool.imap_unordered(process_item, tasks, chunksize=1), 1):
                if k % 100 == 0 or k == len(tasks):
                    print(f'[{k}/{len(tasks)}] {time.time() - t0:.0f}s', flush=True)
    build_tables(out_dir)


if __name__ == '__main__':
    main()
