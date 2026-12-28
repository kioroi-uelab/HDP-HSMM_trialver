#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手法比較図（論文 第3節）に使う「世帯 × 1週間」の候補を選ぶ。
261223_comparison.md の 8. で使った選び方を、スクリプトとして保存したもの。

対象: 6 世帯（80, 84, 115, 124, 155, 170 号地）× FY2024・FY2025、月曜始まりの 7 日間
項目: エアコン_LD（電力）、照明_LD（電力）、ガス使用量（ガス）、熱量(給湯)（熱）
使う系列: 本番（100 シード）のコンセンサスのモード系列 smoothed_state（-2 = 待機、-1 = ノイズ）

条件（4 項目すべてで満たすこと）
  1. 待機以外の時刻が 10% 以上
  2. ノイズの割合（ノイズの時刻 ÷ 待機以外の時刻）が 2% 以下
  3. 現れるモード（0 以上の状態）が 2 つ以上
並べ方: 4 項目のモード数の合計が多い順（同じなら、待機以外の割合の最小値が大きい順）

出力: comparison_followup/figure_weeks.csv（全週と、条件を満たすかどうか）

実行:
  cd ~/H/HDP-HSMM_trialver/まとめ
  ../hsmm_env/bin/python3 select_figure_weeks.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULT = HERE.parent / 'result_seed100'
ITEMS = ['エアコン_LD', '照明_LD', 'ガス使用量', '熱量(給湯)']
HOUSES = ['80', '84', '124', '115', '155', '170']
YEARS = [2024, 2025]
MIN_ACTIVE, MAX_NOISE, MIN_MODES = 0.10, 0.02, 2


def load(fy, house, item):
    base = RESULT / f'大林新星和不動産_FY{fy}' / f'{house}号地' / item / 'nmax_exploration' / 'Nmax20'
    dirs = sorted(p for p in base.glob('*') if p.is_dir()) if base.exists() else []
    if not dirs:
        return None
    d = dirs[-1]
    dt = pd.read_csv(d / 'hsmm_state_sequence_all.csv', usecols=['datetime'], parse_dates=['datetime'])['datetime']
    c = pd.read_csv(next(d.glob('ensemble_states_*.csv')), usecols=['smoothed_state'])['smoothed_state']
    n = min(len(dt), len(c))
    return pd.DataFrame({'dt': dt[:n].values, 'c': c[:n].values})


def main():
    rows = []
    for fy in YEARS:
        for house in HOUSES:
            per = {it: load(fy, house, it) for it in ITEMS}
            if any(v is None for v in per.values()):
                continue
            days = pd.to_datetime(per[ITEMS[0]].dt).dt.normalize().unique()
            for start in days:
                if pd.Timestamp(start).dayofweek != 0:
                    continue
                end = start + np.timedelta64(7, 'D')
                row = {'fy': fy, 'house': house, 'week_start': str(pd.Timestamp(start).date())}
                complete = True
                for it in ITEMS:
                    p = per[it]
                    w = p[(p.dt >= start) & (p.dt < end)].c
                    if len(w) < 7 * 48:
                        complete = False
                        break
                    n_active = int((w != -2).sum())
                    row[f'{it}_active'] = n_active / len(w)
                    row[f'{it}_noise'] = int((w == -1).sum()) / max(n_active, 1)
                    row[f'{it}_modes'] = len(set(w) - {-1, -2})
                if not complete:
                    continue
                row['min_active'] = min(row[f'{it}_active'] for it in ITEMS)
                row['max_noise'] = max(row[f'{it}_noise'] for it in ITEMS)
                row['min_modes'] = min(row[f'{it}_modes'] for it in ITEMS)
                row['sum_modes'] = sum(row[f'{it}_modes'] for it in ITEMS)
                rows.append(row)
    df = pd.DataFrame(rows)
    df['ok_active'] = df.min_active >= MIN_ACTIVE
    df['ok_noise'] = df.max_noise <= MAX_NOISE
    df['ok_modes'] = df.min_modes >= MIN_MODES
    df['ok_all'] = df.ok_active & df.ok_noise & df.ok_modes
    df = df.sort_values(['ok_all', 'sum_modes', 'min_active'], ascending=False)
    out = HERE / 'comparison_followup'
    out.mkdir(exist_ok=True)
    df.to_csv(out / 'figure_weeks.csv', index=False, encoding='utf-8-sig')
    print(f'全 {len(df)} 週、条件を満たす週 {int(df.ok_all.sum())}')
    cols = ['fy', 'house', 'week_start', 'min_active', 'max_noise', 'min_modes', 'sum_modes', 'ok_all']
    print(df[df.ok_all].head(10)[cols].round(3).to_string(index=False))
    print(df[(df.house == '80') & (df.week_start == '2025-01-20')][cols].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
