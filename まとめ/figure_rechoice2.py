#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手法比較図の例を、3 項目（ガス使用量を外す）で規則どおりに選び直す
（論文側の依頼 paper/plans/handoff/261229_request_figure_rechoice2.md）

figure_rechoice.py（261228 の依頼）からの変更点
  - 項目: エアコン_LD・照明_LD・熱量(給湯) の 3 つ
  - コンセンサスの分割: 20 回の ARI の「中央値」に最も近い分割（20 回は偶数なので、中央値は 10 番目と 11 番目の
    平均になり、その 2 つが同じ距離になる。依頼に定めがないので、分割番号の小さい方を選び、同点の分割も記録する）
  - 週の同点: モード数の合計が同じなら日付の早い週


1. 世帯・年度・週の選び方
   - 候補: 3 項目（エアコン_LD・照明_LD・熱量(給湯)）がそろっている全世帯 × FY2021〜FY2025 の
     月曜始まりの週のうち、次の 3 条件を 3 項目すべてで満たす週（本番 100 シードのコンセンサス smoothed_state で判定）
       待機以外の時刻 ≥ 10%、ノイズ（ノイズ時刻 ÷ 待機以外の時刻）≤ 2%、モード数 ≥ 2
     条件を満たす週が 1 つ以上ある世帯・年度だけを残す
   - 典型度: 3 項目それぞれで
       d = |1 シードの ARI（全ペアの平均）− 0.576| + |コンセンサスの ARI（20 回の分割の平均）− 0.883|
     を計算して合計する（待機以外の時刻、通年。値は comparison_metrics/comparison_items.csv）
   - 世帯・年度: 合計が最も小さいもの
   - 週: その世帯・年度で条件を満たす週のうち、3 項目のモード数の合計が最も多い週（同じなら早い週）
2. 帯の選び方（項目ごと）
   - 1 シード 3 本: 各シードの「他のシードとの ARI の平均」と、全ペアの ARI の中央値との差が小さい順に 3 つ
   - コンセンサス 2 本: default_rng(0) で作った 20 回の分割（comparison_metrics.py と同じ順序）のうち、
     2 組のコンセンサスどうしの ARI がその項目の 20 回の中央値に最も近い分割
3. 単位: 電力は生データが Wh/30min なので、2 倍して平均出力 W で出す（元の値の列も残す）。
   ガス・熱は MJ/30min、水量は L/30min のまま

実行:
  cd ~/H/HDP-HSMM_trialver/まとめ
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../hsmm_env/bin/python3 -u figure_rechoice2.py --n-jobs 8
"""
import argparse
import importlib.util
import json
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RESULT = REPO / 'result_seed100'
OUT_ROOT = HERE / 'comparison_followup' / 'rechoice2'

_spec = importlib.util.spec_from_file_location('cf', HERE / 'comparison_followup.py')
cf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cf)
cm = cf.cm

ITEMS = ['エアコン_LD', '照明_LD', '熱量(給湯)']
YEARS = [2021, 2022, 2023, 2024, 2025]
EVAL_HOUSES = {'80', '84', '115', '124', '155', '170'}  # DBSCAN パラメータを決めた評価用の 6 世帯
MIN_ACTIVE, MAX_NOISE, MIN_MODES = 0.10, 0.02, 2
REF_SINGLE, REF_CONSENSUS = 0.576, 0.883  # 261223 の全項目の中央値（待機以外の時刻）
STANDBY, NOISE = -2, -1


def display_unit(item):
    """(表示単位, 生データの単位, 倍率)"""
    if item in cf.MJ_TARGETS:
        return 'MJ/30min', 'MJ/30min', 1.0
    if item in cf.L_TARGETS:
        return 'L/30min', 'L/30min', 1.0
    return 'W', 'Wh/30min', 2.0  # 電力: Wh/30min × 2 = 平均出力 W


# ---------------------------------------------------------------- 1. 週の条件
def load_consensus(fy, house, item):
    base = RESULT / f'大林新星和不動産_FY{fy}' / f'{house}号地' / item / 'nmax_exploration' / 'Nmax20'
    dirs = sorted(p for p in base.glob('*') if p.is_dir()) if base.exists() else []
    if not dirs:
        return None
    d = dirs[-1]
    dt = pd.read_csv(d / 'hsmm_state_sequence_all.csv', usecols=['datetime'], parse_dates=['datetime'])['datetime']
    c = pd.read_csv(next(d.glob('ensemble_states_*.csv')), usecols=['smoothed_state'])['smoothed_state']
    n = min(len(dt), len(c))
    return pd.DataFrame({'dt': dt[:n].values, 'c': c[:n].values})


def scan_weeks(args):
    fy, house = args
    per = {it: load_consensus(fy, house, it) for it in ITEMS}
    if any(v is None for v in per.values()):
        return []
    rows = []
    days = pd.to_datetime(per[ITEMS[0]].dt).dt.normalize().unique()
    for start in days:
        if pd.Timestamp(start).dayofweek != 0:
            continue
        end = start + np.timedelta64(7, 'D')
        row = {'fy': fy, 'house': house, 'week_start': str(pd.Timestamp(start).date())}
        ok = True
        for it in ITEMS:
            p = per[it]
            w = p[(p.dt >= start) & (p.dt < end)].c
            if len(w) < 7 * 48:
                ok = False
                break
            n_active = int((w != STANDBY).sum())
            row[f'{it}_active'] = n_active / len(w)
            row[f'{it}_noise'] = int((w == NOISE).sum()) / max(n_active, 1)
            row[f'{it}_modes'] = len(set(w) - {NOISE, STANDBY})
        if not ok:
            continue
        row['min_active'] = min(row[f'{it}_active'] for it in ITEMS)
        row['max_noise'] = max(row[f'{it}_noise'] for it in ITEMS)
        row['min_modes'] = min(row[f'{it}_modes'] for it in ITEMS)
        row['sum_modes'] = sum(row[f'{it}_modes'] for it in ITEMS)
        rows.append(row)
    return rows


def choose_house_week(n_jobs, out):
    houses = sorted({p.name.replace('号地', '') for fy in YEARS
                     for p in (RESULT / f'大林新星和不動産_FY{fy}').glob('*号地')}, key=int)
    with Pool(n_jobs) as pool:
        weeks = pd.DataFrame([r for rows in pool.map(scan_weeks, [(fy, h) for fy in YEARS for h in houses])
                              for r in rows])
    weeks['ok_all'] = ((weeks.min_active >= MIN_ACTIVE) & (weeks.max_noise <= MAX_NOISE)
                       & (weeks.min_modes >= MIN_MODES))
    weeks.to_csv(out / 'weeks_all.csv', index=False, encoding='utf-8-sig')

    items = pd.read_csv(HERE / 'comparison_metrics' / 'comparison_items.csv', dtype={'house': str})
    items = items[items['item'].isin(ITEMS)].copy()
    items['d'] = ((items.single_ari_active_mean - REF_SINGLE).abs()
                  + (items.consensus_ari_active_mean - REF_CONSENSUS).abs())
    hy = []
    for (fy, house), g in items.groupby(['fy', 'house']):
        if set(g['item']) != set(ITEMS) or g.d.isna().any():
            continue
        w = weeks[(weeks.fy == fy) & (weeks.house == house) & weeks.ok_all]
        row = {'fy': int(fy), 'house': house, 'n_ok_weeks': len(w), 'd_sum': float(g.d.sum()),
               'in_eval_houses': house in EVAL_HOUSES}
        for _, r in g.iterrows():
            row[f"{r['item']}_single_ari"] = r['single_ari_active_mean']
            row[f"{r['item']}_consensus_ari"] = r['consensus_ari_active_mean']
            row[f"{r['item']}_d"] = r['d']
        hy.append(row)
    hy = pd.DataFrame(hy).sort_values('d_sum')
    hy.to_csv(out / 'house_year_typicality.csv', index=False, encoding='utf-8-sig')
    eligible = hy[hy.n_ok_weeks > 0]
    best = eligible.iloc[0]
    w = weeks[(weeks.fy == best.fy) & (weeks.house == best.house) & weeks.ok_all]
    w = w.sort_values(['sum_modes', 'week_start'], ascending=[False, True])
    return weeks, hy, eligible, best, w.iloc[0]


# ---------------------------------------------------------------- 2. 帯
def build_bands(fy, house, week_start, out):
    start = pd.Timestamp(week_start)
    end = start + pd.Timedelta(days=7)
    raw = pd.read_csv(cf.DATA_ROOT / f'{house}号地' / f'{house}_30Min.csv', usecols=['日時'] + ITEMS)
    raw['日時'] = pd.to_datetime(raw['日時'])
    base = pd.read_csv(HERE / 'comparison_metrics' / 'comparison_items.csv', dtype={'house': str})

    info = {'fy': int(fy), 'house': house, 'start': str(start), 'end_exclusive': str(end), 'items': {}}
    states_rows, means_rows, meas_rows = [], [], []
    for item in ITEMS:
        d = cf.item_dir(fy, house, item)
        summaries, sequences, seed_ids, max_t, S = cf.load_item(d)
        dt = pd.to_datetime(pd.read_csv(d / 'hsmm_state_sequence_all.csv', usecols=['datetime'])['datetime'])[:max_t]
        active = S[:, 0] != 0
        week = ((dt >= start) & (dt < end)).to_numpy()
        unit, raw_unit, factor = display_unit(item)

        # 1 シード 3 本
        A, N, flat = cf.pair_matrix(S[active])
        med = float(np.median(flat))
        per_seed = np.nanmean(A, axis=1)
        dev = np.abs(per_seed - med)
        order = np.argsort(dev, kind='stable')
        idx = list(order[:3])
        seeds = [seed_ids[i] for i in idx]

        # コンセンサス: 20 回の分割を作り直し、ARI が 20 回の平均に最も近い分割
        rng = np.random.default_rng(cm.RNG_SEED)
        splits = []
        for k in range(cm.N_SPLITS):
            perm = rng.permutation(seed_ids)
            h = len(perm) // 2
            g1, g2 = sorted(perm[:h]), sorted(perm[h:2 * h])
            c1, n1 = cm.consensus(summaries, sequences, g1, max_t)
            c2, n2 = cm.consensus(summaries, sequences, g2, max_t)
            splits.append(dict(k=k + 1, g1=g1, g2=g2, c1=c1, c2=c2, n1=n1, n2=n2,
                               ari=adjusted_rand_score(c1[active], c2[active]),
                               nmi=normalized_mutual_info_score(c1[active], c2[active])))
        aris = np.array([s['ari'] for s in splits])
        mean_ari = float(aris.mean())
        median_ari = float(np.median(aris))
        dist = np.abs(aris - median_ari)
        ties = [int(k) + 1 for k in np.flatnonzero(np.isclose(dist, dist.min(), rtol=0, atol=1e-12))]
        pick = splits[ties[0] - 1]  # 同点（浮動小数点の誤差 1e-12 以内）なら分割番号の小さい方
        ref = base[(base.fy == fy) & (base.house == house) & (base['item'] == item)].iloc[0]

        info['items'][item] = {
            'dir': str(d.relative_to(REPO)),
            'unit': unit, 'raw_unit': raw_unit, 'factor_to_unit': factor,
            'single_pair_ari_median': med,
            'single_pair_ari_mean': float(flat.mean()),
            'chosen_seeds': [int(s) for s in seeds],
            'chosen_seed_rank': {int(seed_ids[i]): r + 1 for r, i in enumerate(idx)},
            'chosen_seed_mean_ari_vs_others': {int(seed_ids[i]): float(per_seed[i]) for i in idx},
            'chosen_pairwise_ari': {f'{seed_ids[i]}-{seed_ids[j]}': float(A[i, j]) for i, j in combinations(idx, 2)},
            'chosen_pairwise_nmi': {f'{seed_ids[i]}-{seed_ids[j]}': float(N[i, j]) for i, j in combinations(idx, 2)},
            'consensus_split_index': pick['k'],
            'consensus_split_ari': float(pick['ari']),
            'consensus_split_nmi': float(pick['nmi']),
            'consensus_split_clusters': [int(pick['n1']), int(pick['n2'])],
            'consensus_20_ari_median': median_ari,
            'consensus_split_ties': ties,
            'consensus_20_ari_mean': mean_ari,
            'consensus_20_ari_sd': float(aris.std()),
            'consensus_20_nmi_mean': float(np.mean([s['nmi'] for s in splits])),
            'consensus_20_nmi_sd': float(np.std([s['nmi'] for s in splits])),
            'consensus_20_ari_all': [float(a) for a in aris],
            'check_vs_comparison_items': {'consensus_ari_active_mean': float(ref.consensus_ari_active_mean),
                                          'single_ari_active_mean': float(ref.single_ari_active_mean)},
            'consensus_group1_seeds': [int(s) for s in pick['g1']],
            'consensus_group2_seeds': [int(s) for s in pick['g2']],
        }

        rv = raw.set_index('日時')[item].reindex(dt).fillna(0).to_numpy()  # 学習時と同じく欠損は 0
        bands = {f'seed_{s:02d}': np.where(S[:, seed_ids.index(s)] == 0, STANDBY, S[:, seed_ids.index(s)])
                 for s in seeds}
        bands['consensus_group1'] = pick['c1']
        bands['consensus_group2'] = pick['c2']
        for band, lab in bands.items():
            states_rows.append(pd.DataFrame({'item': item, 'band': band, 'datetime': dt[week].to_numpy(),
                                             'state': lab[week]}))
            m = cf.state_means(rv, lab).rename(columns={'mean_consumption': 'mean_raw'})
            m['mean_consumption'] = m['mean_raw'] * factor
            m['unit'] = unit
            m['raw_unit'] = raw_unit
            m.insert(0, 'band', band)
            m.insert(0, 'item', item)
            means_rows.append(m[['item', 'band', 'state', 'mean_consumption', 'unit', 'mean_raw', 'raw_unit', 'n_time']])
        meas_rows.append(pd.DataFrame({'item': item, 'datetime': dt[week].to_numpy(), 'value': rv[week] * factor,
                                       'unit': unit, 'value_raw': rv[week], 'raw_unit': raw_unit,
                                       'is_standby': ~active[week]}))

    pd.concat(states_rows).to_csv(out / 'states.csv', index=False, encoding='utf-8-sig')
    pd.concat(meas_rows).to_csv(out / 'measured.csv', index=False, encoding='utf-8-sig')
    pd.concat(means_rows).to_csv(out / 'state_means.csv', index=False, encoding='utf-8-sig')
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-jobs', type=int, default=8)
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    weeks, hy, eligible, best, week = choose_house_week(args.n_jobs, OUT_ROOT)
    print(f'候補週: 全 {len(weeks)} 週、条件を満たす週 {int(weeks.ok_all.sum())}')
    print(f'世帯・年度: 全 {len(hy)}、条件を満たす週がある {len(eligible)}')
    cols = ['fy', 'house', 'd_sum', 'n_ok_weeks', 'in_eval_houses']
    print(eligible.head(3).round(4).to_string(index=False))
    print(f'選んだ週: {week.week_start}（モード数の合計 {week.sum_modes}）')

    out = OUT_ROOT / f'figure_{best.house}_FY{int(best.fy)}_{pd.Timestamp(week.week_start):%Y%m%d}'
    out.mkdir(parents=True, exist_ok=True)
    info = build_bands(int(best.fy), best.house, week.week_start, out)
    info['selection'] = {
        'n_weeks_all': int(len(weeks)), 'n_weeks_ok': int(weeks.ok_all.sum()),
        'n_house_years': int(len(hy)), 'n_house_years_eligible': int(len(eligible)),
        'top3': eligible.head(3).to_dict(orient='records'),
        'chosen_week': {k: (v.item() if hasattr(v, 'item') else v) for k, v in week.to_dict().items()},
        'in_eval_houses': bool(best.in_eval_houses),
    }
    (out / 'info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2, default=str))
    print(f'出力: {out}')


if __name__ == '__main__':
    main()
