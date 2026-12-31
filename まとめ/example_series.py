#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
推定例の候補の選び直し: 系列（世帯 × 項目 × 年度）を 1 年で選び、その中で週を選ぶ
（論文側の依頼 paper/plans/handoff/261231_request_example_series.md、図の形は案 B）

使う推定結果: 本番 100 シードのコンセンサス（smoothed_state と confidence = c_t）。読むだけで変えない。
共通の関数は example_candidates.py（コミット 970a3c4）から読み込む。

規則
  系列（1 年で見る。年度 = 4/1〜翌 3/31 の 30 分コマ）
    S1 代表的: ARI の改善（コンセンサス − 1 シードの平均、待機以外・通年）が全 8,524 系列の上位 20〜60 %
    S2 状態が 1 年を通して読める:
         待機・ノイズ以外の「主な状態」（待機以外の時刻の 5 % 以上、かつ 20 日以上に出る状態）が 2〜4 個
         主な状態に入らない状態の時刻の合計が、待機以外の時刻の 1 % 以下（ほぼ全部が主な状態で説明できる）
         主な状態のどの 2 つも、平均消費量か平均継続時間（通年）が 1.5 倍以上違う
         ノイズ（-1）が待機以外の時刻の 2 % 以下（依頼にはないが、前回と同じ値で追加。ノイズが多いとヒートマップに灰色が目立つため）
    S3 日ごとのくり返し: R_year が、対象 10 項目の全系列の R_year の中央値以上（R_year の定義は下。
       固定値 0.3 で試したら 1 年では値が小さく、10 項目中 4 項目で候補がなくなったため、相対の基準にした）
    S4 季節の妥当性:
         熱量(床暖房): 6〜9 月の待機以外の割合 ≤ 2 %
         エアコン_*: 冷房期（6〜9 月）か暖房期（12〜3 月）の待機以外の割合が、中間期（4・5・10・11 月）より大きい
         それ以外の項目: 条件なし（明らかに合わない系列があれば手で見て書く）
    S5 待機の時刻が年度の 20 % 以上
    S6 欠測（生データの NaN と時刻の抜け）が年度の 5 % 以下
    S7 評価用 6 世帯（80, 84, 115, 124, 155, 170）を外す
  使う季節: 月ごとの待機以外の割合が、最も多い月の 1/3 以上の月（通年に出る項目ではほぼ全月になる）
  R_year: 使う季節の日について、主な状態ごとに、各日の「1 時間ごとのその状態のコマ数」（24 次元）の
          日どうしのピアソン相関の平均（全ての日の組。その状態が出ない日・一日中その状態の日を含む組は 0）を、
          主な状態の時間の割合で重みづけして合計（前回の R を 1 年に広げたもの）
  項目ごとに、条件を満たす系列のうち R_year の最も大きい系列を候補にする

  週（選んだ系列の中で。月曜始まりの 7 日、7 日とも使う季節の中）
    W1 欠測 0
    W2 その週に出る、待機・ノイズ以外の状態が 2 個以上で、それぞれ 2 日以上に出る。ノイズがその週の待機以外の時刻の 2 % 以下
    W3 典型的: 年（使う季節）の P と週の P の差 D が小さい。P[状態, 時] = その時（0〜23 時）のコマのうち、その状態のコマの割合
       （主な状態について 24 × K）。D = 全要素の差の絶対値の平均
    W4 c_t < 0.5 のコマが 1〜12 個の週を優先: D が最小値の 1.25 倍以内の週の中で、W4 を満たす週を先に、次に D の小さい順、
       同じなら早い週

単位: 電力の生データは Wh/30min なので 2 倍して平均出力 W。熱は MJ/30min、湯量は L/30min。
図: 負の値は 0 で切る（学習では 0.1 以下なので待機扱い）。

実行:
  cd ~/H/HDP-HSMM_trialver/まとめ
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../hsmm_env/bin/python3 -u example_series.py --n-jobs 8
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import example_candidates as ec

HERE = Path(__file__).resolve().parent
OUT = HERE / 'example_series'

ITEMS = ['熱量(給湯)', '熱量(追い炊き)', '水栓・シャワー', '風呂', 'エアコン_LD', '熱量(床暖房)',
         'キッチン', '食洗機', '洗濯機', 'エアコン_寝室']
YEARS = ec.YEARS
EVAL_HOUSES = ec.EVAL_HOUSES
STANDBY, NOISE = ec.STANDBY, ec.NOISE
MAJOR_SHARE, MAJOR_DAYS, MINOR_TOTAL = 0.05, 20, 0.01
MIN_STATES, MAX_STATES, DISTINCT = 2, 4, 1.5
MAX_NOISE = 0.02
MIN_STANDBY, MAX_MISSING = 0.20, 0.05
FLOOR_SUMMER_MAX = 0.02
SEASON_FRAC = 1 / 3
TOP_LO, TOP_HI = 0.20, 0.60
NEAR, LOW_C, LOW_MIN, LOW_MAX = 1.25, 0.5, 1, 12
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600']
C_STANDBY, C_NOISE, C_MISSING = '#efefef', '#9c9c9c', '#ffffff'


def year_frame(fy, house, item, raw):
    """年度の全コマ（17,520 / 17,568）にそろえた表。欠測 = 生データ NaN または時刻の抜け"""
    p = ec.load_series(fy, house, item, raw)
    if p is None:
        return None
    full = pd.date_range(f'{fy}-04-01', f'{fy + 1}-03-31 23:30', freq='30min')
    y = p.drop(columns='dir').set_index('dt').reindex(full)
    y.index.name = 'dt'
    y = y.reset_index()
    y['missing'] = y.raw.isna()
    y['state'] = y.state.fillna(STANDBY).astype(int)
    y['c'] = y.c.fillna(1.0)
    y['value'] = y.value.fillna(0.0)
    y['day'] = y.dt.dt.normalize()
    y['hour'] = y.dt.dt.hour
    y['month'] = y.dt.dt.month
    return y, p['dir'].iloc[0]


def day_hour_counts(s, k):
    """(日数, 24) その状態のコマ数"""
    return (s == k).reshape(-1, 24, 2).sum(axis=2).astype(float)


def mean_pair_corr(a):
    """各行（日）どうしのピアソン相関の、全ての組の平均（定数の行を含む組は 0）"""
    a = a - a.mean(axis=1, keepdims=True)
    nrm = np.linalg.norm(a, axis=1)
    ok = nrm > 0
    n = len(a)
    if n < 2:
        return 0.0
    b = a[ok] / nrm[ok, None]
    m = b @ b.T
    s = (m.sum() - np.trace(m)) / 2
    return float(s / (n * (n - 1) / 2))


def profile(s, hours, ks):
    """P[状態, 時]"""
    P = np.zeros((len(ks), 24))
    for j, k in enumerate(ks):
        for h in range(24):
            m = hours == h
            P[j, h] = (s[m] == k).mean() if m.any() else 0.0
    return P


def series_metrics(y, item):
    s = y.state.to_numpy()
    n = len(s)
    act = s != STANDBY
    n_act = int(act.sum())
    rec = {'n_slots': n, 'standby': 1 - n_act / n, 'missing': float(y.missing.mean()),
           'active': n_act / n, 'noise': int((s == NOISE).sum()) / max(n_act, 1),
           'c_mean_year': float(y.c.mean()), 'low_c_frac_year': float((y.c < LOW_C).mean()),
           'c_mean_year_active': float(y.c[act].mean()) if n_act else np.nan}
    mon = y.groupby('month').state.apply(lambda x: float((x != STANDBY).mean()))
    rec['monthly_active'] = {int(k): float(v) for k, v in mon.items()}
    rec['summer_active'] = float((y.state[y.month.isin([6, 7, 8, 9])] != STANDBY).mean())
    rec['cool_active'] = rec['summer_active']
    rec['heat_active'] = float((y.state[y.month.isin([12, 1, 2, 3])] != STANDBY).mean())
    rec['mid_active'] = float((y.state[y.month.isin([4, 5, 10, 11])] != STANDBY).mean())
    season = sorted(int(m) for m, v in mon.items() if mon.max() > 0 and v >= SEASON_FRAC * mon.max())
    rec['season_months'] = season
    st = ec.state_table(pd.DataFrame({'state': s, 'value': y.value.to_numpy()}))
    present = sorted(set(s) - {STANDBY, NOISE})
    days_of = {k: int(y.day[s == k].nunique()) for k in present}
    major = [k for k in present if (s == k).sum() / max(n_act, 1) >= MAJOR_SHARE and days_of[k] >= MAJOR_DAYS]
    major = sorted(major, key=lambda k: st[k]['mean'])
    minor_total = sum(int((s == k).sum()) for k in present if k not in major) / max(n_act, 1)
    distinct = True
    for i in range(len(major)):
        for j in range(i + 1, len(major)):
            a, b = st[major[i]], st[major[j]]
            rm = max(a['mean'], b['mean']) / max(min(a['mean'], b['mean']), 1e-9)
            rd = max(a['dur_min'], b['dur_min']) / min(a['dur_min'], b['dur_min'])
            distinct &= max(rm, rd) >= DISTINCT
    rec.update({'n_states_all': len(present), 'major': major, 'n_major': len(major),
                'minor_total': minor_total, 'distinct': bool(distinct)})
    # R_year（使う季節の日）
    ins = y.month.isin(season).to_numpy()
    ss = s[ins]
    tot = sum(int((ss == k).sum()) for k in major)
    R = 0.0
    for k in major:
        if tot:
            R += int((ss == k).sum()) / tot * mean_pair_corr(day_hour_counts(ss, k))
    rec['R_year'] = R
    # 季節の妥当性
    if item == '熱量(床暖房)':
        rec['season_ok'] = rec['summer_active'] <= FLOOR_SUMMER_MAX
    elif item.startswith('エアコン'):
        rec['season_ok'] = max(rec['cool_active'], rec['heat_active']) > rec['mid_active']
    else:
        rec['season_ok'] = True
    rec['_st'] = st
    return rec


def scan_house(house):
    rawp = ec.DATA_ROOT / f'{house}号地' / f'{house}_30Min.csv'
    if not rawp.exists():
        return []
    cols = pd.read_csv(rawp, nrows=0).columns
    use = ['日時'] + [c for c in {ec.COLUMN.get(i, i) for i in ITEMS} if c in cols]
    raw = pd.read_csv(rawp, usecols=use)
    raw['日時'] = pd.to_datetime(raw['日時'])
    raw = raw.drop_duplicates('日時').set_index('日時')
    rows = []
    for fy in YEARS:
        for item in ITEMS:
            if ec.COLUMN.get(item, item) not in raw.columns:
                continue
            r = year_frame(fy, house, item, raw)
            if r is None:
                continue
            y, d = r
            m = series_metrics(y, item)
            m.pop('_st')
            m.update({'fy': fy, 'house': house, 'item': item, 'result_dir': d,
                      'major': ' '.join(map(str, m['major'])), 'season_months': ' '.join(map(str, m['season_months'])),
                      'monthly_active': json.dumps(m['monthly_active'])})
            rows.append(m)
    return rows


def choose_week(y, major):
    s = y.state.to_numpy()
    season = set(int(v) for v in y.attrs['season'])
    ins = y.month.isin(season).to_numpy()
    P_year = profile(s[ins], y.hour.to_numpy()[ins], major)
    rows = []
    for start in y.day.unique():
        start = pd.Timestamp(start)
        if start.dayofweek != 0:
            continue
        w = y[(y.dt >= start) & (y.dt < start + pd.Timedelta(days=7))]
        if len(w) < 336 or not set(w.month.unique()) <= season:
            continue
        ws = w.state.to_numpy()
        present = sorted(set(ws) - {STANDBY, NOISE})
        days = {k: int(w.day[ws == k].nunique()) for k in present}
        rows.append({'week_start': str(start.date()), 'n_missing': int(w.missing.sum()),
                     'n_states': len(present), 'states_ok': len(present) >= 2 and all(v >= 2 for v in days.values()),
                     'D': float(np.abs(profile(ws, w.hour.to_numpy(), major) - P_year).mean()),
                     'n_low_c': int((w.c < LOW_C).sum()), 'c_mean': float(w.c.mean()),
                     'noise_slots': int((ws == NOISE).sum()),
                     'noise': int((ws == NOISE).sum()) / max(int((ws != STANDBY).sum()), 1)})
    wk = pd.DataFrame(rows)
    ok = wk[(wk.n_missing == 0) & wk.states_ok & (wk.noise <= MAX_NOISE)].copy()
    if ok.empty:
        return wk, None
    near = ok[ok.D <= NEAR * ok.D.min()].copy()
    near['low_c_pref'] = near.n_low_c.between(LOW_MIN, LOW_MAX)
    best = near.sort_values(['low_c_pref', 'D', 'week_start'], ascending=[False, True, True]).iloc[0]
    return wk, best


def describe_states(y, w, major, st, unit):
    out = []
    s = y.state.to_numpy()
    rl_w = ec.run_lengths(w.state.to_numpy())
    for lab, k in enumerate(major, 1):
        m = s == k
        hrs = y.hour[m].value_counts()
        mons = y.month[m].value_counts()
        mw = (w.state == k).to_numpy()
        hw = w.hour[mw].value_counts()
        out.append({
            'label': lab, 'state': int(k), 'unit': unit,
            'mean_year': st[k]['mean'], 'dur_min_year': st[k]['dur_min'],
            'share_of_active_year': float(m.sum() / max((s != STANDBY).sum(), 1)),
            'n_days_year': int(y.day[m].nunique()),
            'peak_hours_year': ec.hour_ranges(hrs[hrs >= 0.5 * hrs.max()].index.tolist()),
            'peak_months_year': sorted(int(v) for v in mons[mons >= 0.5 * mons.max()].index),
            'mean_week': float(w.value[mw].mean()) if mw.any() else None,
            'dur_min_week': float(np.mean(rl_w[k]) * 30) if k in rl_w else None,
            'n_week': int(mw.sum()), 'n_days_week': int(w.day[mw].nunique()),
            'peak_hours_week': ec.hour_ranges(hw[hw >= 0.5 * hw.max()].index.tolist()) if mw.any() else '',
        })
    return out


def plot_b(y, w, major, item, title, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle
    plt.rcParams['font.family'] = 'Noto Sans CJK JP'
    plt.rcParams['font.size'] = 6
    unit, _ = ec.unit_of(item)
    lab = {k: i for i, k in enumerate(major)}  # 0..3
    # 色の番号: 0..3 = 状態, 4 = 待機, 5 = ノイズ, 6 = 欠測, 7 = 主な状態以外
    code = np.full(len(y), 4)
    s = y.state.to_numpy()
    for k, i in lab.items():
        code[s == k] = i
    code[s == NOISE] = 5
    code[(s != STANDBY) & (s != NOISE) & ~np.isin(s, major)] = 7
    code[y.missing.to_numpy()] = 6
    cmap = ListedColormap(COLORS + [C_STANDBY, C_NOISE, C_MISSING, '#555555'])
    ndays = len(y) // 48
    fig = plt.figure(figsize=(81 / 25.4, 95 / 25.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[58, 24, 9], hspace=0.12)
    ax = fig.add_subplot(gs[0])
    ax.imshow(code.reshape(ndays, 48), aspect='auto', cmap=cmap, vmin=-0.5, vmax=7.5, interpolation='nearest',
              extent=[0, 24, ndays, 0])
    d0 = y.day.iloc[0]
    ws = (w.day.iloc[0] - d0).days
    ax.add_patch(Rectangle((0, ws), 24, 7, fill=False, ec='k', lw=0.8))
    ax.set_xticks(range(0, 25, 6))
    ax.set_xlabel('時刻', labelpad=1)
    ms = pd.date_range(d0, periods=12, freq='MS')
    ax.set_yticks([(m - d0).days for m in ms])
    ax.set_yticklabels([f'{m.month}月' for m in ms])
    ax.set_title(title, fontsize=6)
    ax.tick_params(length=2, pad=1)
    # 下: 週
    a2 = fig.add_subplot(gs[1])
    a3 = fig.add_subplot(gs[2], sharex=a2)
    x = w.dt.to_numpy()
    v = np.clip(w.value.to_numpy(), 0, None)
    a2.plot(x, v, color='0.3', lw=0.4, zorder=3)
    ws_ = w.state.to_numpy()
    from matplotlib.patches import Patch
    for k, i in lab.items():
        m = ws_ == k
        if m.any():
            a2.bar(x[m], v[m], width=1 / 48, align='edge', color=COLORS[i], zorder=2, lw=0)
    m = ws_ == NOISE
    if m.any():
        a2.bar(x[m], v[m], width=1 / 48, align='edge', color=C_NOISE, zorder=2, lw=0)
    handles = [Patch(color=COLORS[i], label=f'状態{i + 1}') for i in range(len(major))]
    handles += [Patch(fc=C_STANDBY, ec='0.6', lw=0.3, label='待機'), Patch(color=C_NOISE, label='ノイズ')]
    a2.set_ylabel(unit, labelpad=1)
    a2.legend(handles=handles, fontsize=5, ncol=6, loc='upper left', frameon=False, handlelength=1,
              columnspacing=0.8)
    a2.tick_params(labelbottom=False, length=2, pad=1)
    a3.plot(x, w.c.to_numpy(), color='0.2', lw=0.5, drawstyle='steps-post')
    a3.axhline(0.5, color='0.5', lw=0.5, ls='--')
    a3.set_ylim(0, 1.05)
    a3.set_yticks([0, 1])
    a3.set_ylabel('$c_t$', labelpad=1)
    a3.xaxis.set_major_locator(mdates.DayLocator())
    a3.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
    a3.tick_params(length=2, pad=1)
    for d in pd.date_range(w.day.iloc[0], periods=8, freq='D'):
        a2.axvline(d, color='0.85', lw=0.4, zorder=1)
        a3.axvline(d, color='0.85', lw=0.4)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.95, bottom=0.05)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-jobs', type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    ci = pd.read_csv(HERE / 'comparison_metrics' / 'comparison_items.csv', dtype={'house': str})
    ci = ci.dropna(subset=['single_ari_active_mean', 'consensus_ari_active_mean']).copy()
    ci['d_ari'] = ci.consensus_ari_active_mean - ci.single_ari_active_mean
    ci['d_nmi'] = ci.consensus_nmi_active_mean - ci.single_nmi_active_mean
    n_all = len(ci)
    for c in ['d_ari', 'd_nmi', 'consensus_ari_active_mean', 'consensus_nmi_active_mean']:
        ci[f'top_{c}'] = ci[c].rank(ascending=False, method='min') / n_all

    houses = sorted({p.name.replace('号地', '') for fy in YEARS
                     for p in (ec.RESULT / f'大林新星和不動産_FY{fy}').glob('*号地')}, key=int)
    with Pool(args.n_jobs) as pool:
        ser = pd.DataFrame([r for rows in pool.map(scan_house, houses) for r in rows])
    ser['house'] = ser.house.astype(str)
    ser = ser.merge(ci[['fy', 'house', 'item', 'd_ari', 'd_nmi', 'top_d_ari', 'top_d_nmi',
                        'single_ari_active_mean', 'consensus_ari_active_mean',
                        'single_nmi_active_mean', 'consensus_nmi_active_mean',
                        'top_consensus_ari_active_mean', 'top_consensus_nmi_active_mean']],
                    on=['fy', 'house', 'item'], how='left')
    ser['S1_typical'] = ser.top_d_ari.between(TOP_LO, TOP_HI)
    ser['S2_states'] = (ser.n_major.between(MIN_STATES, MAX_STATES) & (ser.minor_total <= MINOR_TOTAL)
                        & (ser.distinct == True) & (ser.noise <= MAX_NOISE))  # noqa: E712
    MIN_R = float(ser.R_year.median())
    print(f'R_year の中央値（S3 の基準）: {MIN_R:.4f}')
    ser['S3_repeat'] = ser.R_year >= MIN_R
    ser['S4_season'] = ser.season_ok == True  # noqa: E712
    ser['S5_standby'] = ser.standby >= MIN_STANDBY
    ser['S6_missing'] = ser.missing <= MAX_MISSING
    ser['S7_not_eval'] = ~ser.house.isin(EVAL_HOUSES)
    conds = ['S1_typical', 'S2_states', 'S3_repeat', 'S4_season', 'S5_standby', 'S6_missing', 'S7_not_eval']
    ser['ok'] = ser[conds].all(axis=1)
    ser.to_csv(OUT / 'series_all.csv', index=False, encoding='utf-8-sig')

    # 条件ごとの通過数（項目ごと、条件を順に足していったときに残る系列）
    funnel = []
    for item in ITEMS:
        g = ser[ser['item'] == item]
        row = {'item': item, 'n_series': len(g)}
        keep = pd.Series(True, index=g.index)
        for c in conds:
            keep &= g[c]
            row[c] = int(keep.sum())
        funnel.append(row)
    funnel = pd.DataFrame(funnel)
    funnel.to_csv(OUT / 'funnel.csv', index=False, encoding='utf-8-sig')
    print(funnel.to_string(index=False))

    cands = []
    for item in ITEMS:
        g = ser[(ser['item'] == item) & ser.ok].sort_values(['R_year', 'fy', 'house'], ascending=[False, True, True])
        for _, b in g.iterrows():  # 週が見つからなければ次の系列
            rawp = ec.DATA_ROOT / f'{b.house}号地' / f'{b.house}_30Min.csv'
            col = ec.COLUMN.get(item, item)
            raw = pd.read_csv(rawp, usecols=['日時', col])
            raw['日時'] = pd.to_datetime(raw['日時'])
            raw = raw.drop_duplicates('日時').set_index('日時')
            y, d = year_frame(int(b.fy), b.house, item, raw)
            m = series_metrics(y, item)
            st = m.pop('_st')
            major = m['major']
            y.attrs['season'] = m['season_months']
            wk, best = choose_week(y, major)
            if best is None:
                continue
            start = pd.Timestamp(best.week_start)
            w = y[(y.dt >= start) & (y.dt < start + pd.Timedelta(days=7))].reset_index(drop=True)
            unit, _ = ec.unit_of(item)
            desc = describe_states(y, w, major, st, unit)
            tag = f'{item}_{b.house}_FY{int(b.fy)}_{start:%Y%m%d}'.replace('(', '').replace(')', '').replace('・', '')
            title = f'{item}  {b.house}号地 FY{int(b.fy)}  週 {start:%Y-%m-%d}〜{start + pd.Timedelta(days=6):%m-%d}'
            plot_b(y, w, major, item, title, OUT / f'{tag}.png')
            n_neg_week = int((w.raw < 0).sum())
            w[['dt', 'value', 'raw', 'state', 'c']].rename(columns={
                'dt': 'datetime', 'raw': 'value_raw', 'state': 'smoothed_state', 'c': 'confidence'}) \
                .assign(unit=unit).to_csv(OUT / f'{tag}_week.csv', index=False, encoding='utf-8-sig')
            wk.to_csv(OUT / f'{tag}_weeks.csv', index=False, encoding='utf-8-sig')
            rec = {k: (v.item() if hasattr(v, 'item') else v) for k, v in b.to_dict().items()}
            rec.update({'week': best.to_dict(), 'states_desc': desc, 'png': f'{tag}.png',
                        'n_negative_raw_year': int((y.raw < 0).sum()), 'n_negative_raw_week': n_neg_week,
                        'n_weeks_considered': int(len(wk)),
                        'n_weeks_ok': int(((wk.n_missing == 0) & wk.states_ok & (wk.noise <= MAX_NOISE)).sum()),
                        'next_series': g[g.index != b.name].head(3)[['fy', 'house', 'R_year', 'top_d_ari']]
                        .to_dict(orient='records')})
            cands.append(rec)
            print(f"{item}: {b.house}号地 FY{int(b.fy)} R={b.R_year:.3f} 週 {best.week_start} D={best.D:.4f} "
                  f"c<0.5={int(best.n_low_c)} 状態{len(major)}")
            break
        else:
            print(f'{item}: 候補なし')
    (OUT / 'candidates.json').write_text(json.dumps({
        'n_series_all_metrics': n_all,
        'rules': {'top_d_ari': [TOP_LO, TOP_HI], 'major_share': MAJOR_SHARE, 'major_days': MAJOR_DAYS,
                  'minor_total': MINOR_TOTAL, 'n_states': [MIN_STATES, MAX_STATES], 'distinct': DISTINCT,
                  'min_R': MIN_R, 'min_standby': MIN_STANDBY, 'max_missing': MAX_MISSING,
                  'floor_summer_max': FLOOR_SUMMER_MAX, 'season_frac': SEASON_FRAC,
                  'near': NEAR, 'low_c': [LOW_C, LOW_MIN, LOW_MAX]},
        'candidates': cands}, ensure_ascii=False, indent=2, default=str))
    print(f'出力: {OUT}')


if __name__ == '__main__':
    main()
