#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
論文第 3 節の推定例（案 B）に著者が選んだ系列: 154 号地・食洗機・FY2022（アンケートが 2022 年 12 月のため、それを含む年度）。
週は example_series.py の週の規則（W1〜W4）を、2022 年 12 月に始まる週に限って当てはめて選ぶ。
この系列は example_series.py の系列の条件のうち S3（R_year 0.116 < 0.123）だけを満たさない（著者の判断で採用）。

出力（まとめ/example_series/house154_FY2022/）:
  食洗機_154_FY2022_<週>.png        案 B の試し描き
  食洗機_154_FY2022_<週>_week.csv   週の 30 分値（value は W = Wh/30min × 2）・状態・c_t
  食洗機_154_FY2022_year.csv        年のヒートマップ用（全コマの状態・c_t・欠測）
  食洗機_154_FY2022_info.json       系列の値・状態の説明・12 月の週の比較

実行:
  cd ~/H/HDP-HSMM_trialver/まとめ
  ../hsmm_env/bin/python3 example_final_154.py
"""
import sys, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import pandas as pd, numpy as np
import example_series as es, example_candidates as ec
item = '食洗機'
out = es.OUT / 'house154_FY2022'
raw = pd.read_csv(ec.DATA_ROOT / '154号地' / '154_30Min.csv', usecols=['日時', item])
raw['日時'] = pd.to_datetime(raw['日時']); raw = raw.drop_duplicates('日時').set_index('日時')
y, d = es.year_frame(2022, '154', item, raw)
m = es.series_metrics(y, item); st = m.pop('_st'); y.attrs['season'] = m['season_months']
wk, best_year = es.choose_week(y, m['major'])
dec = wk[(wk.n_missing == 0) & wk.states_ok & (wk.noise <= es.MAX_NOISE) & wk.week_start.str.startswith('2022-12')].copy()
near = dec[dec.D <= es.NEAR * dec.D.min()].copy()
near['low_c_pref'] = near.n_low_c.between(es.LOW_MIN, es.LOW_MAX)
b = near.sort_values(['low_c_pref', 'D', 'week_start'], ascending=[False, True, True]).iloc[0]
print(dec[['week_start', 'D', 'n_low_c', 'c_mean', 'n_states']].to_string(index=False))
start = pd.Timestamp(b.week_start)
w = y[(y.dt >= start) & (y.dt < start + pd.Timedelta(days=7))].reset_index(drop=True)
desc = es.describe_states(y, w, m['major'], st, 'W')
es.plot_b(y, w, m['major'], item, f'食洗機  154号地 FY2022  週 {start:%Y-%m-%d}〜{start + pd.Timedelta(days=6):%m-%d}', out / '食洗機_154_FY2022_20221205.png' if b.week_start=='2022-12-05' else out / f'食洗機_154_FY2022_{start:%Y%m%d}.png')
w[['dt', 'value', 'raw', 'state', 'c']].rename(columns={'dt': 'datetime', 'raw': 'value_raw', 'state': 'smoothed_state', 'c': 'confidence'}).assign(unit='W').to_csv(out / f'食洗機_154_FY2022_{start:%Y%m%d}_week.csv', index=False, encoding='utf-8-sig')
# 年のヒートマップ用（全コマ）
y[['dt', 'state', 'c', 'missing']].rename(columns={'dt': 'datetime', 'state': 'smoothed_state', 'c': 'confidence'}).to_csv(out / '食洗機_154_FY2022_year.csv', index=False, encoding='utf-8-sig')
s = pd.read_csv(es.OUT / 'series_all.csv', dtype={'house': str})
r = s[(s.house == '154') & (s.fy == 2022) & (s['item'] == item)].iloc[0]
info = {'week': b.to_dict(), 'result_dir': d, 'states': desc, 'series': {k: (v.item() if hasattr(v, 'item') else v) for k, v in r.to_dict().items()},
        'dec_weeks': dec.to_dict(orient='records')}
(out / '食洗機_154_FY2022_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str))
print('選んだ週', b.week_start, 'D %.4f' % b.D, 'c<0.5', int(b.n_low_c), 'c平均 %.3f' % b.c_mean)
for x in desc: print(x)
print({k: r[k] for k in ['single_ari_active_mean','consensus_ari_active_mean','top_d_ari','top_consensus_ari_active_mean','single_nmi_active_mean','consensus_nmi_active_mean','top_d_nmi','top_consensus_nmi_active_mean','c_mean_year','low_c_frac_year','standby','missing','noise','R_year','n_major','minor_total']})
print(d)
