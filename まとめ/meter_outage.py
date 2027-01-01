#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
計測の停止（値が NaN ではなく 0 で記録された期間）の洗い出し
（論文側の依頼 paper/plans/handoff/270101_request_meter_outage.md）。集計だけで、推定結果は変えない。

計測の系統（生データの列の並びと、154 号地の停止期間にどの列が 0 になったかで分けた）
  HEMS（電力）: 売電〜SM' の列（EF発電・ガス使用量・SM' を含む）
  SOFC・給湯器（ガス・熱）: 熱量*・ガス消費量*・湯消費量*・EF発電量*

停止の規則（日単位。日 = 0:00〜23:30 の 48 コマ）
  HEMS: 冷蔵庫と買電の、その日の値がすべて 0（NaN を含まない）の日が 2 日以上続く期間
  ガス・熱: ガス消費量（燃料電池＋熱源機）と EF発電量の、その日の値がすべて 0 の日が 2 日以上続く期間
  （どちらも、ふつうは 0 にならない 2 列の組。冷蔵庫は常に動き、SOFC は常に発電してガスを使うため）
  候補の期間について、同じ系統のほかの列がすべて 0 かを確かめ、0 でない値の割合を記録する
  手がかりの列が年度を通してすべて 0（NaN なし）の世帯・年度は「年度を通して 0」として停止と分けて記録する
  候補の期間に、もう一方の系統で人が住んでいる様子があるかを見る（other_system_activity_ratio）:
    HEMS の候補 → ガス・熱側の湯消費量の 1 日の合計、ガス・熱の候補 → HEMS の生活系の回路（照明_LD・キッチン・
    洗面所・浴室・食洗機・洗濯機・IH・電子レンジ）の 1 日の合計が、その世帯のふつうの日（どちらの候補でもない日）の中央値の何倍か
  判定（judge）: ほかの列の 1 % 超に値がある → not_outage / もう一方も止まっているか比べられない → unknown /
    比 ≥ 0.5 → outage（住んでいるのに計測が 0） / 比 < 0.5 → absent_or_outage（不在の可能性もある）
  影響の集計は outage の日を本数とし、候補すべて（not_outage を除く）を上限として並べる
欠測（NaN）: 手がかりの 2 列がその日すべて NaN の日を、停止とは別に数える（missing_nan）。時刻の抜け（行が無い日）も別に数える

出力: まとめ/meter_outage/
  outage_periods.csv   停止の期間（世帯・系統・開始日・終了日・日数・年度ごとの日数・ほかの列の確認）
  outage_days.csv      世帯 × 日の判定（系統ごとに 停止 / NaN / 行なし / ふつう）
  series_impact.csv    推定の全系列（comparison_items.csv）ごとの、年度内の停止日数と割合
  weeks_impact.csv     停止にかかる世帯週（月曜始まり 7 日）
  summary.json         集計

実行:
  cd ~/H/HDP-HSMM_trialver/まとめ
  ../hsmm_env/bin/python3 -u meter_outage.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_ROOT = Path('/home/ioroi/H/data/12_一括処理後データ/大林新星和不動産')
OUT = HERE / 'meter_outage'
YEARS = [2021, 2022, 2023, 2024, 2025]
START, END = pd.Timestamp('2021-04-01'), pd.Timestamp('2026-03-31')
MIN_DAYS = 2
KEYS = {'HEMS': ['冷蔵庫', '買電'], 'GAS': ['ガス消費量（燃料電池＋熱源機）', 'EF発電量']}
LIFE = ['照明_LD', 'キッチン', '洗面所・浴室', '食洗機', '洗濯機', 'IH', '電子レンジ']
WATER = '湯消費量'
PRESENT = 0.5


def system_of_column(col):
    if col in ('日時', 'day', 'Temp_Osaka', 'Temp_maruyama'):
        return None
    if col.startswith(('熱量', 'ガス消費量', '湯消費量', 'EF発電量')):
        return 'GAS'
    return 'HEMS'


def system_of_item(item):
    """推定結果のフォルダ名（列名から（）を外したもの）→ 系統"""
    if item in ('風呂', '水栓・シャワー') or item.startswith(('熱量', 'ガス消費量', '湯消費量', 'EF発電量')):
        return 'GAS'
    return 'HEMS'


def fy_of(day):
    return day.year if day.month >= 4 else day.year - 1


def runs(mask_days):
    """True の連続区間 [(開始, 終了)]（pd.Series index=日）"""
    out, start, prev = [], None, None
    for d, v in mask_days.items():
        if v and start is None:
            start = d
        if not v and start is not None:
            out.append((start, prev))
            start = None
        prev = d
    if start is not None:
        out.append((start, prev))
    return out


def scan_house(house):
    p = DATA_ROOT / f'{house}号地' / f'{house}_30Min.csv'
    df = pd.read_csv(p)
    df['日時'] = pd.to_datetime(df['日時'])
    df = df.drop_duplicates('日時')
    df = df[(df['日時'] >= START) & (df['日時'] < END + pd.Timedelta(days=1))]
    df['day'] = df['日時'].dt.normalize()
    days = pd.date_range(START, END, freq='D')
    cols = {s: [c for c in df.columns if system_of_column(c) == s] for s in KEYS}
    g = df.groupby('day')
    n_rows = g.size().reindex(days, fill_value=0)
    day_rows, periods, nodev = [], [], []
    fy_idx = pd.Series([fy_of(d) for d in days], index=days)
    # 生活の手がかり（系統ごとに、人が住んでいれば毎日動くもの）の 1 日の合計
    life = [c for c in LIFE if c in df.columns]
    activity = {'HEMS': g[life].sum(min_count=1).sum(axis=1, min_count=1).reindex(days),
                'GAS': g[WATER].sum(min_count=1).reindex(days)}
    cand, allnan, nodev_fy = {}, {}, {}
    for s, keys in KEYS.items():
        az = pd.Series(True, index=days)
        an = pd.Series(True, index=days)
        for k in keys:
            az &= g[k].apply(lambda x: bool((x.notna() & (x == 0)).all())).reindex(days, fill_value=False)
            an &= g[k].apply(lambda x: bool(x.isna().all())).reindex(days, fill_value=False)
        az &= n_rows >= 48  # 行がそろっている日だけ
        nodev_fy[s] = set()
        for fy in YEARS:  # 年度を通して手がかりの列がすべて 0（NaN なし）
            sub = df[(df['日時'] >= f'{fy}-04-01') & (df['日時'] < f'{fy + 1}-04-01')]
            if len(sub) and all((sub[k].notna() & (sub[k] == 0)).all() for k in keys):
                nodev_fy[s].add(fy)
                nodev.append({'house': house, 'system': s, 'fy': fy})
        cand[s] = az & ~fy_idx.isin(nodev_fy[s])
        allnan[s] = an
    other = {'HEMS': 'GAS', 'GAS': 'HEMS'}
    for s in KEYS:
        o = other[s]
        base_o = activity[o][~cand[o] & ~cand[s] & (activity[o] > 0)]  # もう一方の系統の、ふつうの日
        for a, b in runs(cand[s]):
            n = (b - a).days + 1
            if n < MIN_DAYS:
                continue
            inp = (days >= a) & (days <= b)
            vals = df[(df['day'] >= a) & (df['day'] <= b)][cols[s]]
            nonzero = (vals.fillna(0) != 0)
            share = float(nonzero.to_numpy().mean())
            per = activity[o][inp]
            ratio = float(per.mean() / base_o.median()) if len(base_o) and base_o.median() > 0 and per.notna().any() else np.nan
            overlap = int(cand[o][inp].sum())
            if share > 0.01:
                judge = 'not_outage'        # ほかの列に値がある（手がかりの 2 列だけが 0）
            elif overlap == n or np.isnan(ratio):
                judge = 'unknown'           # もう一方の系統も止まっている、または欠測で比べられない
            elif ratio >= PRESENT:
                judge = 'outage'            # もう一方の系統では住んでいる様子がある → 計測の停止
            else:
                judge = 'absent_or_outage'  # もう一方の系統も少ない → 不在（旅行・空き家）の可能性
            rec = {'house': house, 'system': s, 'start': str(a.date()), 'end': str(b.date()), 'days': n,
                   'other_cols_nonzero_share': share,
                   'other_cols_with_nonzero': ' '.join(c for c in cols[s] if nonzero[c].any()),
                   'n_cols': len(cols[s]), 'other_system_activity_ratio': ratio,
                   'other_system_candidate_days': overlap, 'judge': judge}
            rng_ = pd.date_range(a, b)
            for fy in YEARS:
                rec[f'days_FY{fy}'] = int(((rng_ >= f'{fy}-04-01') & (rng_ < f'{fy + 1}-04-01')).sum())
            periods.append(rec)
    for s in KEYS:
        lab = pd.Series('', index=days)
        for r in [r for r in periods if r['system'] == s]:
            lab[(days >= r['start']) & (days <= r['end'])] = r['judge']
        for d in days:
            if n_rows[d] == 0:
                st = 'no_rows'
            elif lab[d] == 'outage':
                st = 'outage'
            elif lab[d] in ('absent_or_outage', 'unknown'):
                st = 'candidate_' + lab[d]
            elif allnan[s][d]:
                st = 'missing_nan'
            elif fy_of(d) in nodev_fy[s]:
                st = 'zero_all_year'
            else:
                st = 'normal'
            day_rows.append({'house': house, 'system': s, 'day': str(d.date()), 'fy': fy_of(d), 'status': st,
                             'n_rows': int(n_rows[d])})
    return periods, day_rows, nodev


def main():
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    houses = sorted({p.name.replace('号地', '') for fy in YEARS
                     for p in (HERE.parent / 'result_seed100' / f'大林新星和不動産_FY{fy}').glob('*号地')}, key=int)
    with Pool(8) as pool:
        res = pool.map(scan_house, houses)
    periods = pd.DataFrame([r for p, _, _ in res for r in p])
    days = pd.DataFrame([r for _, d, _ in res for r in d])
    nodev = pd.DataFrame([r for _, _, n in res for r in n])
    periods.to_csv(OUT / 'outage_periods.csv', index=False, encoding='utf-8-sig')
    days.to_csv(OUT / 'outage_days.csv', index=False, encoding='utf-8-sig')
    nodev.to_csv(OUT / 'no_device_years.csv', index=False, encoding='utf-8-sig')

    # 集計
    summ = {'n_houses': len(houses), 'houses': houses, 'rule_min_days': MIN_DAYS, 'keys': KEYS}
    summ['status_days'] = days.groupby(['system', 'fy', 'status']).size().unstack(fill_value=0).reset_index().to_dict(orient='records')
    # 世帯日の分母: その年度に推定結果のある世帯
    have = {fy: sorted(p.name.replace('号地', '') for p in (HERE.parent / 'result_seed100' / f'大林新星和不動産_FY{fy}').glob('*号地'))
            for fy in YEARS}
    tab = []
    for s in KEYS:
        for fy in YEARS:
            dd = days[(days.system == s) & (days.fy == fy) & days.house.isin(have[fy])]
            tab.append({'system': s, 'fy': fy, 'n_houses': len(have[fy]), 'house_days': len(dd),
                        'outage_days': int((dd.status == 'outage').sum()),
                        'outage_houses': int(dd[dd.status == 'outage'].house.nunique()),
                        'candidate_days': int(dd.status.str.startswith('candidate').sum()),
                        'candidate_houses': int(dd[dd.status.str.startswith('candidate')].house.nunique()),
                        'nan_days': int((dd.status == 'missing_nan').sum()), 'no_rows_days': int((dd.status == 'no_rows').sum()),
                        'zero_all_year_days': int((dd.status == 'zero_all_year').sum())})
    tab = pd.DataFrame(tab)
    tab['outage_share'] = tab.outage_days / tab.house_days
    tab['upper_share'] = (tab.outage_days + tab.candidate_days) / tab.house_days
    tab.to_csv(OUT / 'summary_by_year.csv', index=False, encoding='utf-8-sig')
    summ['by_year'] = tab.to_dict(orient='records')

    # 推定への影響
    ci = pd.read_csv(HERE / 'comparison_metrics' / 'comparison_items.csv', dtype={'house': str})
    od = days[days.status == 'outage']
    cnt = od.groupby(['house', 'system', 'fy']).size()
    ou = days[(days.status == 'outage') | days.status.str.startswith('candidate')]
    cnt_u = ou.groupby(['house', 'system', 'fy']).size()
    ndays_fy = {fy: len(pd.date_range(f'{fy}-04-01', f'{fy + 1}-03-31')) for fy in YEARS}
    ci['system'] = ci['item'].map(system_of_item)
    ci['outage_days'] = [int(cnt.get((h, s, fy), 0)) for h, s, fy in zip(ci.house, ci.system, ci.fy)]
    ci['outage_share_fy'] = ci.outage_days / ci.fy.map(ndays_fy)
    ci['upper_days'] = [int(cnt_u.get((h, s, fy), 0)) for h, s, fy in zip(ci.house, ci.system, ci.fy)]
    ci['upper_share_fy'] = ci.upper_days / ci.fy.map(ndays_fy)
    imp = ci[['fy', 'house', 'item', 'system', 'outage_days', 'outage_share_fy', 'upper_days', 'upper_share_fy']]
    imp.to_csv(OUT / 'series_impact.csv', index=False, encoding='utf-8-sig')
    summ['n_series'] = len(imp)
    summ['n_series_with_outage'] = int((imp.outage_days > 0).sum())
    summ['series_with_outage_by_system'] = imp[imp.outage_days > 0].groupby('system').size().to_dict()
    summ['series_outage_share_desc'] = imp[imp.outage_days > 0].outage_share_fy.describe().to_dict()
    summ['n_series_with_upper'] = int((imp.upper_days > 0).sum())
    summ['series_with_upper_by_system'] = imp[imp.upper_days > 0].groupby('system').size().to_dict()
    summ['series_upper_share_desc'] = imp[imp.upper_days > 0].upper_share_fy.describe().to_dict()
    bins = [0, 0.05, 0.1, 0.25, 0.5, 1.01]
    summ['series_outage_share_bins'] = pd.cut(imp[imp.outage_days > 0].outage_share_fy, bins).value_counts().sort_index().astype(int).rename(str).to_dict()

    # 分類への影響の見当: 月曜始まりの世帯週
    weeks_all = {}
    for tag, src in [('outage', od), ('upper', ou)]:
        x = src.copy()
        x['day'] = pd.to_datetime(x.day)
        x['week'] = x.day - pd.to_timedelta(x.day.dt.dayofweek, unit='D')
        w_ = x.groupby(['house', 'system', 'week']).size().rename('days_in_week').reset_index()
        hw_ = w_.groupby(['house', 'week']).days_in_week.max()
        weeks_all[tag] = {s_: {'weeks_any': int((w_.system == s_).sum()),
                               'weeks_full7': int(((w_.system == s_) & (w_.days_in_week == 7)).sum())} for s_ in KEYS}
        weeks_all[tag]['either'] = {'weeks_any': int(len(hw_)), 'weeks_full7': int((hw_ == 7).sum())}
    summ['weeks_main_and_upper'] = weeks_all
    od2 = od.copy()
    od2['day'] = pd.to_datetime(od2.day)
    od2['week'] = od2.day - pd.to_timedelta(od2.day.dt.dayofweek, unit='D')
    wk = od2.groupby(['house', 'system', 'week']).size().rename('outage_days_in_week').reset_index()
    wk.to_csv(OUT / 'weeks_impact.csv', index=False, encoding='utf-8-sig')
    summ['weeks'] = {s: {'weeks_with_any_outage_day': int((wk.system == s).sum()),
                         'weeks_fully_outage': int(((wk.system == s) & (wk.outage_days_in_week == 7)).sum())}
                     for s in KEYS}
    hw = wk.groupby(['house', 'week']).outage_days_in_week.max()
    summ['weeks']['either_system'] = {'weeks_with_any_outage_day': int(len(hw)), 'weeks_fully_outage': int((hw == 7).sum())}
    (OUT / 'summary.json').write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
    print(periods.to_string(index=False))
    print(tab.to_string(index=False))
    print(json.dumps({k: summ[k] for k in ['n_series', 'n_series_with_outage', 'series_with_outage_by_system',
                                           'series_outage_share_desc', 'series_outage_share_bins', 'n_series_with_upper',
                                           'series_with_upper_by_system', 'weeks_main_and_upper']}, ensure_ascii=False, indent=1))
    print('年度を通して 0 の世帯年度:', len(nodev))
    if len(nodev):
        print(nodev.to_string(index=False))


if __name__ == '__main__':
    main()
