#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手法比較の追加計算（論文側の依頼 paper/plans/handoff/261228_request_comparison_followup.md）

(A) 状態数をそろえた比較（--aligned、全項目）
    各シードの状態系列で、待機以外の各状態を、本番の 100 シード DBSCAN（eps=0.25, min_samples=30）の
    クラスタ番号に置き換える（どのクラスタにも入らない状態は -1、待機は -2）。多数決・平滑化はしない。
    置き換えたシードどうしの全ペア（4,950 組）の ARI / NMI を、待機以外の時刻で計算する。

(B) 比較図の素材（--figure、80号地 FY2024、2025-01-20〜26、4 項目）
    - 1 シードの帯 3 本: 各シードの「他のシードとの ARI（待機以外）の平均」が、全ペアの ARI の中央値に
      近いシードを選ぶ。4 項目で同じシード番号にそろえる（4 項目の |平均 − 中央値| の順位の合計が小さい順）
    - コンセンサスの帯 2 本: comparison_metrics.py の 50/50 分割の 1 回目（default_rng(0) の最初の分割）
    - 状態系列・実測値・状態ごとの平均消費量を CSV に出す

実行:
  cd ~/H/HDP-HSMM_trialver/まとめ
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../hsmm_env/bin/python3 -u comparison_followup.py --aligned --n-jobs 10
  ../hsmm_env/bin/python3 -u comparison_followup.py --figure
"""
import argparse
import importlib.util
import json
import time
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT_ROOT = HERE / 'comparison_followup'
DATA_ROOT = Path('/home/ioroi/H/data/12_一括処理後データ/大林新星和不動産')

_spec = importlib.util.spec_from_file_location('cm', HERE / 'comparison_metrics.py')
cm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cm)
grid, rsm = cm.grid, cm.rsm

STANDBY, NOISE = -2, -1

FIG_FY, FIG_HOUSE = 2024, '80'
FIG_ITEMS = ['エアコン_LD', '照明_LD', 'ガス使用量', '熱量(給湯)']
FIG_START, FIG_END = pd.Timestamp('2025-01-20'), pd.Timestamp('2025-01-27')  # 終わりは含まない
MJ_TARGETS = ["ガス使用量", "熱量(給湯)", "熱量(追い炊き)", "熱量(床暖房)", "熱量燃料電池排熱利用",
              "ガス消費量燃料電池＋熱源機", "ガス消費量（燃料電池＋熱源機）", "ガス消費量熱源機", "ガス消費量燃料電池"]
L_TARGETS = ["湯消費量", "風呂", "水栓シャワー"]


def unit_of(item):
    """run_state_matching_dbscan.py の散布図の単位表示と同じ規則"""
    return 'L' if item in L_TARGETS else 'MJ' if item in MJ_TARGETS else 'W'


# ---------------------------------------------------------------- 共通
def load_item(ts_dir):
    summaries, sequences = rsm.load_data_from_folder(ts_dir)
    seed_ids = sorted(set(summaries) & set(sequences))
    max_t = max(len(sequences[s]) for s in seed_ids)
    S = np.column_stack([sequences[s]['state'].to_numpy()[:max_t] for s in seed_ids]).astype(int)
    return summaries, sequences, seed_ids, max_t, S


def full_dbscan_correspondence(summaries, seed_ids):
    """本番と同じ 100 シード DBSCAN の対応表 {seed: {state: cluster}} とクラスタ数"""
    summ = {s: summaries[s] for s in seed_ids}
    df_all, X = grid.build_features(summ)
    if X is None:
        return {s: {} for s in seed_ids}, 0
    ms = max(2, int(round(cm.MIN_SAMPLES_FRAC * len(summ))))
    labels = DBSCAN(eps=cm.EPS, min_samples=ms).fit_predict(X)
    return grid.correspondence_from_labels(df_all, labels, seed_ids), len(set(labels) - {-1})


def map_to_clusters(S, seed_ids, corr):
    """状態系列を代表状態（クラスタ番号）に置き換える。待機 -2、対応のない状態 -1"""
    M = np.full(S.shape, NOISE, dtype=int)
    for j, s in enumerate(seed_ids):
        col = S[:, j]
        for st, cl in corr.get(s, {}).items():
            M[col == st, j] = cl
        M[col == 0, j] = STANDBY
    return M


# ---------------------------------------------------------------- (A) 状態数をそろえた比較
def process_aligned(args):
    ts_dir, fy, house, item, out_json = args
    if out_json.exists():
        return 'skip'
    summaries, _, seed_ids, _, S = load_item(ts_dir)
    active = S[:, 0] != 0
    res = {'fy': fy, 'house': house, 'item': item, 'n_seeds': len(seed_ids), 'n_active_time': int(active.sum())}
    corr, n_cl = full_dbscan_correspondence(summaries, seed_ids)
    M = map_to_clusters(S, seed_ids, corr)[active]
    res['clusters_full'] = int(n_cl)
    if M.shape[0] >= 2:
        n_labels = [len(set(np.unique(M[:, j])) - {NOISE, STANDBY}) for j in range(M.shape[1])]
        res['aligned_labels_median'] = float(np.median(n_labels))
        res['aligned_labels_min'] = int(min(n_labels))
        res['aligned_labels_max'] = int(max(n_labels))
        res['aligned_noise_time_ratio'] = float((M == NOISE).mean())
        a, n = cm.all_pairs_scores(M)
        res['aligned_ari_active_mean'], res['aligned_ari_active_sd'] = cm.summarize(a)
        res['aligned_nmi_active_mean'], res['aligned_nmi_active_sd'] = cm.summarize(n)
    out_json.write_text(json.dumps(res, ensure_ascii=False))
    return 'done'


def run_aligned(n_jobs):
    out = OUT_ROOT / 'aligned'
    (out / 'items').mkdir(parents=True, exist_ok=True)
    tasks = [(ts, fy, h, it, out / 'items' / f'FY{fy}_{h}_{it}.json') for ts, fy, h, it in cm.list_items()]
    t0 = time.time()
    with Pool(n_jobs) as pool:
        for k, _ in enumerate(pool.imap_unordered(process_aligned, tasks, chunksize=1), 1):
            if k % 500 == 0 or k == len(tasks):
                print(f'[{k}/{len(tasks)}] {time.time() - t0:.0f}s', flush=True)

    df = pd.DataFrame([json.loads(p.read_text()) for p in sorted((out / 'items').glob('*.json'))])
    df['house'] = df['house'].astype(str)
    base = pd.read_csv(HERE / 'comparison_metrics' / 'comparison_items.csv', dtype={'house': str})
    df = df.merge(base[['fy', 'house', 'item', 'seed_states_min', 'seed_states_max',
                        'single_ari_active_mean', 'single_nmi_active_mean',
                        'consensus_ari_active_mean', 'consensus_nmi_active_mean']],
                  on=['fy', 'house', 'item'], how='left', validate='one_to_one')
    df.to_csv(out / 'aligned_items.csv', index=False, encoding='utf-8-sig')

    metrics = ['aligned_labels_median', 'aligned_noise_time_ratio', 'aligned_ari_active_mean',
               'aligned_nmi_active_mean', 'aligned_ari_active_sd', 'aligned_nmi_active_sd',
               'single_ari_active_mean', 'single_nmi_active_mean',
               'consensus_ari_active_mean', 'consensus_nmi_active_mean']
    rows = []
    for name, g in [('全体', df)] + [(f'FY{y}', g) for y, g in df.groupby('fy')]:
        for m in metrics:
            x = g[m].dropna()
            rows.append({'group': name, 'metric': m, 'n_items': len(x), 'median': x.median(),
                         'q1': x.quantile(0.25), 'q3': x.quantile(0.75), 'mean': x.mean()})
        v = g.dropna(subset=['aligned_ari_active_mean', 'consensus_ari_active_mean'])
        rows.append({'group': name, 'metric': 'share_consensus_gt_aligned_ari', 'n_items': len(v),
                     'median': (v.consensus_ari_active_mean > v.aligned_ari_active_mean).mean()})
        rows.append({'group': name, 'metric': 'share_consensus_gt_aligned_nmi', 'n_items': len(v),
                     'median': (v.consensus_nmi_active_mean > v.aligned_nmi_active_mean).mean()})
        rows.append({'group': name, 'metric': 'share_aligned_gt_single_ari', 'n_items': len(v),
                     'median': (v.aligned_ari_active_mean > v.single_ari_active_mean).mean()})
    pd.DataFrame(rows).to_csv(out / 'aligned_summary.csv', index=False, encoding='utf-8-sig')
    print(f'{len(df)} 項目を集計: {out}')


# ---------------------------------------------------------------- (B) 比較図の素材
def item_dir(fy, house, item):
    base = REPO / 'result_seed100' / f'大林新星和不動産_FY{fy}' / f'{house}号地' / item / 'nmax_exploration' / 'Nmax20'
    return sorted(p for p in base.iterdir() if p.is_dir())[-1]


def pair_matrix(S_active):
    m = S_active.shape[1]
    a, n = cm.all_pairs_scores(S_active)
    A = np.full((m, m), np.nan)
    N = np.full((m, m), np.nan)
    for p, (i, j) in enumerate(combinations(range(m), 2)):
        A[i, j] = A[j, i] = a[p]
        N[i, j] = N[j, i] = n[p]
    return A, N, a


def state_means(values, labels):
    """ラベルごとの実測値の平均（全年度）と時刻数"""
    d = pd.DataFrame({'v': values, 'l': labels})
    g = d.groupby('l')['v'].agg(['mean', 'size']).reset_index()
    return g.rename(columns={'l': 'state', 'mean': 'mean_consumption', 'size': 'n_time'})


def run_figure():
    out = OUT_ROOT / f'figure_{FIG_HOUSE}_FY{FIG_FY}_{FIG_START:%Y%m%d}'
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(DATA_ROOT / f'{FIG_HOUSE}号地' / f'{FIG_HOUSE}_30Min.csv', usecols=['日時'] + FIG_ITEMS)
    raw['日時'] = pd.to_datetime(raw['日時'])

    info = {'fy': FIG_FY, 'house': FIG_HOUSE, 'start': str(FIG_START), 'end_exclusive': str(FIG_END), 'items': {}}
    loaded = {}
    dev_rank = {}
    for item in FIG_ITEMS:
        d = item_dir(FIG_FY, FIG_HOUSE, item)
        summaries, sequences, seed_ids, max_t, S = load_item(d)
        dt = pd.to_datetime(pd.read_csv(d / 'hsmm_state_sequence_all.csv', usecols=['datetime'])['datetime'])[:max_t]
        active = S[:, 0] != 0
        A, N, flat = pair_matrix(S[active])
        med = float(np.median(flat))
        per_seed = np.nanmean(A, axis=1)
        dev = np.abs(per_seed - med)
        dev_rank[item] = pd.Series(dev).rank(method='min').to_numpy()
        loaded[item] = dict(d=d, summaries=summaries, sequences=sequences, seed_ids=seed_ids, max_t=max_t,
                            S=S, dt=dt, active=active, A=A, N=N, med=med, per_seed=per_seed, dev=dev)

    # 4 項目で同じシードにそろえる: |平均 − 中央値| の順位の合計が小さい順に 3 つ
    seed_ids = loaded[FIG_ITEMS[0]]['seed_ids']
    assert all(loaded[it]['seed_ids'] == seed_ids for it in FIG_ITEMS)
    total_rank = sum(dev_rank[it] for it in FIG_ITEMS)
    chosen_idx = list(np.argsort(total_rank, kind='stable')[:3])
    chosen = [seed_ids[i] for i in chosen_idx]
    info['chosen_seeds'] = [int(s) for s in chosen]
    info['seed_selection'] = ('各項目で、各シードの「他の全シードとの ARI（待機以外の時刻、通年）の平均」と、'
                              '全ペアの ARI の中央値との差の絶対値を求め、4 項目でのその順位の合計が小さい 3 シード')

    states_rows, means_rows, meas_rows = [], [], []
    for item in FIG_ITEMS:
        L = loaded[item]
        S, dt, active = L['S'], L['dt'], L['active']
        rv = raw.set_index('日時')[item].reindex(dt).fillna(0).to_numpy()  # 学習時と同じく欠損は 0
        week = ((dt >= FIG_START) & (dt < FIG_END)).to_numpy()

        # コンセンサス: 50/50 分割の 1 回目
        rng = np.random.default_rng(cm.RNG_SEED)
        perm = rng.permutation(L['seed_ids'])
        h = len(perm) // 2
        g1, g2 = sorted(perm[:h]), sorted(perm[h:2 * h])
        c1, n1 = cm.consensus(L['summaries'], L['sequences'], g1, L['max_t'])
        c2, n2 = cm.consensus(L['summaries'], L['sequences'], g2, L['max_t'])

        # 週の条件（261223 の 8.）
        it_info = {
            'dir': str(L['d'].relative_to(REPO)),
            'unit': unit_of(item),
            'pair_ari_active_median_all_pairs': L['med'],
            'chosen_seed_mean_ari_vs_others': {int(seed_ids[i]): float(L['per_seed'][i]) for i in chosen_idx},
            'chosen_seed_rank_in_item': {int(seed_ids[i]): int(dev_rank[item][i]) for i in chosen_idx},
            'chosen_pairwise_ari_active_full_year': {
                f'{seed_ids[i]}-{seed_ids[j]}': float(L['A'][i, j]) for i, j in combinations(chosen_idx, 2)},
            'chosen_pairwise_nmi_active_full_year': {
                f'{seed_ids[i]}-{seed_ids[j]}': float(L['N'][i, j]) for i, j in combinations(chosen_idx, 2)},
            'chosen_pairwise_ari_active_week': {
                f'{seed_ids[i]}-{seed_ids[j]}': float(adjusted_rand_score(S[week & active, i], S[week & active, j]))
                for i, j in combinations(chosen_idx, 2)},
            'consensus_split1_group1_seeds': [int(s) for s in g1],
            'consensus_split1_group2_seeds': [int(s) for s in g2],
            'consensus_split1_clusters': [int(n1), int(n2)],
            'consensus_split1_ari_active_full_year': float(adjusted_rand_score(c1[active], c2[active])),
            'consensus_split1_nmi_active_full_year': float(normalized_mutual_info_score(c1[active], c2[active])),
            'consensus_split1_ari_active_week': float(adjusted_rand_score(c1[week & active], c2[week & active])),
            'week_active_ratio': float(active[week].mean()),
            'week_noise_ratio_consensus_full100': None,
        }
        # 本番（100 シード）のモード系列で週の条件を確認
        ens = pd.read_csv(next(L['d'].glob('ensemble_states_*.csv')), usecols=['smoothed_state'])['smoothed_state'].to_numpy()[:L['max_t']]
        ew = ens[week]
        it_info['week_noise_ratio_consensus_full100'] = float((ew == NOISE).sum() / max((ew != STANDBY).sum(), 1))
        it_info['week_modes_consensus_full100'] = int(len(set(ew) - {NOISE, STANDBY}))
        it_info['week_active_ratio_consensus_full100'] = float((ew != STANDBY).mean())
        info['items'][item] = it_info

        bands = {f'seed_{s:02d}': S[:, seed_ids.index(s)] for s in chosen}
        bands = {k: np.where(v == 0, STANDBY, v) for k, v in bands.items()}
        bands['consensus_group1'] = c1
        bands['consensus_group2'] = c2
        for band, lab in bands.items():
            states_rows.append(pd.DataFrame({'item': item, 'band': band, 'datetime': dt[week].to_numpy(),
                                             'state': lab[week]}))
            m = state_means(rv, lab)
            m.insert(0, 'band', band)
            m.insert(0, 'item', item)
            m['unit'] = unit_of(item)
            if band.startswith('seed_'):
                summ = L['summaries'][int(band[5:])]
                col = [c for c in summ.columns if c.startswith('mean_')][0]
                m = m.merge(summ[['state', col]].rename(columns={col: 'mean_in_hsmm_summary'}),
                            on='state', how='left')
            means_rows.append(m)
        meas_rows.append(pd.DataFrame({'item': item, 'datetime': dt[week].to_numpy(), 'value': rv[week],
                                       'unit': unit_of(item), 'is_standby': ~active[week]}))

    pd.concat(states_rows).to_csv(out / 'states.csv', index=False, encoding='utf-8-sig')
    pd.concat(meas_rows).to_csv(out / 'measured.csv', index=False, encoding='utf-8-sig')
    pd.concat(means_rows).to_csv(out / 'state_means.csv', index=False, encoding='utf-8-sig')
    (out / 'info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2))
    print(json.dumps(info, ensure_ascii=False, indent=2))
    print(f'出力: {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--aligned', action='store_true')
    ap.add_argument('--figure', action='store_true')
    ap.add_argument('--n-jobs', type=int, default=10)
    args = ap.parse_args()
    if args.figure:
        run_figure()
    if args.aligned:
        run_aligned(args.n_jobs)


if __name__ == '__main__':
    main()
