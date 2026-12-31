#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第 3 節に載せる推定例（1 世帯・1 項目・1 週間）の候補を、項目ごとに規則で選ぶ
（論文側の依頼 paper/plans/handoff/261231_request_example_candidates.md）

使う推定結果: 本番 100 シードのコンセンサス（result_seed100、smoothed_state と confidence = c_t）。
既存の推定結果は読むだけで変えない。

規則（項目ごとに 1 つ選ぶ）
  0. 対象の項目: 依頼の優先順に 熱量(給湯)・熱量(追い炊き)・水栓・シャワー・エアコン_LD・熱量(床暖房)・
     キッチン・食洗機・洗濯機（表に載せる 8 個）。参考に 風呂・エアコン_寝室 も同じ規則で選ぶ
  1. 代表的（系列ごと、通年・待機以外の時刻）:
       改善 = コンセンサスの ARI（20 回の分割の平均）− 1 シードの ARI（全ペアの平均）
     を全系列（comparison_items.csv の、値のある全系列）で順位づけし、上位 20〜60 % の系列だけを残す
     （上位 20 % より良い系列は「極端に良い例」として外す）
  2. 週: 月曜始まりの 7 日（336 コマ）で、次の条件をすべて満たす週
       欠測 0（生データの NaN と、時刻の抜け。学習時は NaN を 0 として扱っている）
       待機以外・ノイズ以外の状態の数が 2〜4
       待機以外の時刻 ≥ 5 %、ノイズ（-1）÷ 待機以外の時刻 ≤ 2 %
       状態どうしが区別できる: その週に出る状態のどの 2 つも、平均消費量（通年）か平均継続時間（通年）が 1.5 倍以上違う
  3. 並べ方（条件を満たす週の中で）
       (a) c_t < 0.5 のコマが 1〜12 個ある週を先に（依頼の条件 5。なくても候補には残す）
       (b) 日ごとのくり返し R が大きい順。R = 各日の「1 時間ごとの待機以外のコマ数」（24 次元）の、
           日どうしのコサイン類似度の平均（活動のない日を含む組は 0 とする）
       (c) 同じなら日付の早い週
     先頭の 1 週をその項目の候補とする

単位: 電力の生データは Wh/30min なので 2 倍して平均出力 W。熱は MJ/30min、湯量は L/30min のまま。

実行:
  cd ~/H/HDP-HSMM_trialver/まとめ
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../hsmm_env/bin/python3 -u example_candidates.py --n-jobs 8
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RESULT = REPO / 'result_seed100'
DATA_ROOT = Path('/home/ioroi/H/data/12_一括処理後データ/大林新星和不動産')
OUT = HERE / 'example_candidates'

MAIN_ITEMS = ['熱量(給湯)', '熱量(追い炊き)', '水栓・シャワー', 'エアコン_LD', '熱量(床暖房)',
              'キッチン', '食洗機', '洗濯機']
EXTRA_ITEMS = ['風呂', 'エアコン_寝室']
ITEMS = MAIN_ITEMS + EXTRA_ITEMS
# 結果フォルダ名 → 生データの列名（学習スクリプトの detect_analysis_targets_from_csv の逆）
COLUMN = {'水栓・シャワー': '湯消費量（水栓・シャワー）', '風呂': '湯消費量（風呂）'}
UNIT = {'熱量(給湯)': ('MJ/30min', 1.0), '熱量(追い炊き)': ('MJ/30min', 1.0), '熱量(床暖房)': ('MJ/30min', 1.0),
        '水栓・シャワー': ('L/30min', 1.0), '風呂': ('L/30min', 1.0)}  # それ以外は電力: Wh/30min × 2 = W
YEARS = [2021, 2022, 2023, 2024, 2025]
EVAL_HOUSES = {'80', '84', '115', '124', '155', '170'}
STANDBY, NOISE = -2, -1
TOP_LO, TOP_HI = 0.20, 0.60
MIN_ACTIVE, MAX_NOISE, MIN_STATES, MAX_STATES, DISTINCT = 0.05, 0.02, 2, 4, 1.5
LOW_C, LOW_MIN, LOW_MAX = 0.5, 1, 12


def unit_of(item):
    return UNIT.get(item, ('W', 2.0))


def item_dir(fy, house, item):
    base = RESULT / f'大林新星和不動産_FY{fy}' / f'{house}号地' / item / 'nmax_exploration' / 'Nmax20'
    dirs = sorted(p for p in base.glob('*') if p.is_dir()) if base.exists() else []
    return dirs[-1] if dirs else None


def load_series(fy, house, item, raw):
    d = item_dir(fy, house, item)
    if d is None:
        return None
    dt = pd.to_datetime(pd.read_csv(d / 'hsmm_state_sequence_all.csv', usecols=['datetime'])['datetime'])
    e = pd.read_csv(next(d.glob('ensemble_states_*.csv')), usecols=['confidence', 'smoothed_state'])
    n = min(len(dt), len(e))
    col = COLUMN.get(item, item)
    v = raw[col].reindex(dt[:n].to_numpy())
    _, f = unit_of(item)
    return pd.DataFrame({'dt': dt[:n].to_numpy(), 'state': e.smoothed_state[:n].to_numpy().astype(int),
                         'c': e.confidence[:n].to_numpy(), 'raw': v.to_numpy(),
                         'value': v.fillna(0).to_numpy() * f, 'dir': str(d.relative_to(REPO))})


def run_lengths(states):
    """状態ごとの連続区間の長さ（コマ数）のリスト"""
    out = {}
    s = np.asarray(states)
    if len(s) == 0:
        return out
    cut = np.flatnonzero(np.diff(s)) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, len(s)]
    for a, b in zip(starts, ends):
        out.setdefault(int(s[a]), []).append(b - a)
    return out


def state_table(p):
    """通年の状態ごとの平均消費量・平均継続時間（コンセンサスの連続区間）"""
    rl = run_lengths(p.state)
    g = p.groupby('state')['value'].agg(['mean', 'size'])
    rows = {}
    for k, r in g.iterrows():
        if k in (STANDBY, NOISE):
            continue
        rows[int(k)] = {'mean': float(r['mean']), 'n': int(r['size']),
                        'dur_min': float(np.mean(rl[int(k)]) * 30)}
    return rows


def regularity(w):
    """日ごとのくり返し R。状態ごとに、各日の「1 時間ごとのその状態のコマ数」（24 次元）の、日どうしの
    ピアソン相関の平均をとり、その週の状態の時間の割合で重みづけして合計する。
    その状態が出ない日・一日中その状態の日（時刻の情報がない）を含む組は 0 とする。
    （待機以外かどうかだけで見ると、一日中動いている系列で R = 1 になってしまうため状態ごとに見る）"""
    s = w.state.to_numpy()
    present = sorted(set(s) - {STANDBY, NOISE})
    tot = sum(int((s == k).sum()) for k in present)
    R = 0.0
    for k in present:
        a = (s == k).reshape(7, 24, 2).sum(axis=2).astype(float)
        a = a - a.mean(axis=1, keepdims=True)
        nrm = np.linalg.norm(a, axis=1)
        sims = [0.0 if nrm[i] == 0 or nrm[j] == 0 else float(a[i] @ a[j] / (nrm[i] * nrm[j]))
                for i in range(7) for j in range(i + 1, 7)]
        R += int((s == k).sum()) / tot * float(np.mean(sims))
    n_days = int(((s != STANDBY).reshape(7, 48)).any(axis=1).sum())
    return R, n_days


def hour_ranges(hours):
    """[6, 7, 8, 21] → '6–9時, 21–22時'"""
    hs = sorted(set(hours))
    if not hs:
        return ''
    out, a, b = [], hs[0], hs[0]
    for h in hs[1:]:
        if h == b + 1:
            b = h
        else:
            out.append((a, b))
            a = b = h
    out.append((a, b))
    return ', '.join(f'{x}–{y + 1}時' for x, y in out)


def scan_house(house):
    rawp = DATA_ROOT / f'{house}号地' / f'{house}_30Min.csv'
    if not rawp.exists():
        return []
    cols = pd.read_csv(rawp, nrows=0).columns
    use = ['日時'] + [c for c in {COLUMN.get(i, i) for i in ITEMS} if c in cols]
    raw = pd.read_csv(rawp, usecols=use)
    raw['日時'] = pd.to_datetime(raw['日時'])
    raw = raw.drop_duplicates('日時').set_index('日時')
    rows = []
    for fy in YEARS:
        for item in ITEMS:
            if COLUMN.get(item, item) not in raw.columns:
                continue
            p = load_series(fy, house, item, raw)
            if p is None:
                continue
            st = state_table(p)
            fy_start = pd.Timestamp(f'{fy}-04-01')
            # 年度内の全 30 分コマ（時刻の抜けを数えるため）
            full = pd.date_range(fy_start, f'{fy + 1}-03-31 23:30', freq='30min')
            pidx = p.set_index('dt')
            for start in pd.date_range(fy_start, f'{fy + 1}-03-31', freq='D'):
                if start.dayofweek != 0 or start + pd.Timedelta(days=7) > full[-1] + pd.Timedelta(minutes=30):
                    continue
                slots = pd.date_range(start, periods=336, freq='30min')
                w = pidx.reindex(slots)
                n_gap = int(w.state.isna().sum())
                n_nan = int(w.raw.isna().sum())  # 時刻の抜けも NaN になる
                if n_gap > 0:
                    rows.append({'fy': fy, 'house': house, 'item': item, 'week_start': str(start.date()),
                                 'n_missing': n_nan, 'n_time_gap': n_gap})
                    continue
                w = w.reset_index().rename(columns={'index': 'dt'})
                s = w.state.astype(int)
                n_active = int((s != STANDBY).sum())
                present = sorted(set(s) - {STANDBY, NOISE})
                distinct = True
                for i in range(len(present)):
                    for j in range(i + 1, len(present)):
                        a, b = st[present[i]], st[present[j]]
                        rm = max(a['mean'], b['mean']) / max(min(a['mean'], b['mean']), 1e-9)
                        rd = max(a['dur_min'], b['dur_min']) / min(a['dur_min'], b['dur_min'])
                        if max(rm, rd) < DISTINCT:
                            distinct = False
                R, n_days = regularity(w)
                rows.append({
                    'fy': fy, 'house': house, 'item': item, 'week_start': str(start.date()),
                    'n_missing': n_nan, 'n_time_gap': 0,
                    'active': n_active / 336, 'noise': int((s == NOISE).sum()) / max(n_active, 1),
                    'n_states': len(present), 'states': ' '.join(map(str, present)), 'distinct': distinct,
                    'R': R, 'n_active_days': n_days,
                    'c_mean': float(w.c.mean()), 'n_low_c': int((w.c < LOW_C).sum()),
                    'c_mean_active': float(w.c[s != STANDBY].mean()) if n_active else np.nan,
                })
    return rows


def describe(fy, house, item, week_start):
    rawp = DATA_ROOT / f'{house}号地' / f'{house}_30Min.csv'
    col = COLUMN.get(item, item)
    raw = pd.read_csv(rawp, usecols=['日時', col])
    raw['日時'] = pd.to_datetime(raw['日時'])
    raw = raw.drop_duplicates('日時').set_index('日時')
    p = load_series(fy, house, item, raw)
    st = state_table(p)
    start = pd.Timestamp(week_start)
    w = p[(p.dt >= start) & (p.dt < start + pd.Timedelta(days=7))].reset_index(drop=True)
    unit, f = unit_of(item)
    rlw = run_lengths(w.state)
    desc = []
    present = sorted(set(w.state) - {STANDBY, NOISE}, key=lambda k: st[k]['mean'])
    for rank, k in enumerate(present, 1):
        m = w.state == k
        hrs = w.dt[m].dt.hour.value_counts()
        peak = hrs[hrs >= 0.5 * hrs.max()].index.tolist()
        desc.append({'label': rank, 'state': int(k),
                     'mean_year': st[k]['mean'], 'dur_min_year': st[k]['dur_min'], 'n_year': st[k]['n'],
                     'mean_week': float(w.value[m].mean()), 'dur_min_week': float(np.mean(rlw[k]) * 30),
                     'n_week': int(m.sum()), 'n_days_week': int(w.dt[m].dt.normalize().nunique()),
                     'peak_hours_week': hour_ranges(peak), 'unit': unit})
    return w, desc, p['dir'].iloc[0]


def trial_plot(w, desc, item, title, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'Noto Sans CJK JP'
    unit, _ = unit_of(item)
    cmap = plt.get_cmap('tab10')
    lab = {d['state']: d['label'] for d in desc}
    fig, (ax, axc) = plt.subplots(2, 1, figsize=(8, 3.6), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    x = w.dt
    ax.plot(x, w.value, color='0.3', lw=0.7, zorder=3)
    for k, n in lab.items():
        m = (w.state == k).to_numpy()
        ax.bar(x[m], w.value[m], width=1 / 48, align='edge', color=cmap(n - 1), alpha=0.85,
               label=f'状態{n}', zorder=2)
    m = (w.state == NOISE).to_numpy()
    if m.any():
        ax.bar(x[m], w.value[m], width=1 / 48, align='edge', color='k', label='ノイズ', zorder=2)
    ax.set_ylabel(unit)
    ax.legend(fontsize=7, ncol=5, loc='upper right')
    ax.set_title(title, fontsize=9)
    axc.plot(x, w.c, color='C3', lw=0.8, drawstyle='steps-post')
    axc.axhline(0.5, color='0.5', lw=0.6, ls='--')
    axc.set_ylim(0, 1.05)
    axc.set_ylabel('$c_t$')
    for d in pd.date_range(x.iloc[0].normalize(), periods=8, freq='D'):
        ax.axvline(d, color='0.8', lw=0.5, zorder=1)
        axc.axvline(d, color='0.8', lw=0.5)
    axc.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%m-%d\n%a'))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-jobs', type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. 代表的（改善の順位）
    ci = pd.read_csv(HERE / 'comparison_metrics' / 'comparison_items.csv', dtype={'house': str})
    ci = ci.dropna(subset=['single_ari_active_mean', 'consensus_ari_active_mean']).copy()
    ci['d_ari'] = ci.consensus_ari_active_mean - ci.single_ari_active_mean
    ci['d_nmi'] = ci.consensus_nmi_active_mean - ci.single_nmi_active_mean
    n_all = len(ci)
    for c in ['d_ari', 'd_nmi', 'consensus_ari_active_mean', 'consensus_nmi_active_mean']:
        ci[f'top_{c}'] = ci[c].rank(ascending=False, method='min') / n_all  # 上位何割か（小さいほど良い）
    ci['typical'] = ci.top_d_ari.between(TOP_LO, TOP_HI)

    # 2. 週
    houses = sorted({p.name.replace('号地', '') for fy in YEARS
                     for p in (RESULT / f'大林新星和不動産_FY{fy}').glob('*号地')}, key=int)
    with Pool(args.n_jobs) as pool:
        weeks = pd.DataFrame([r for rows in pool.map(scan_house, houses) for r in rows])
    weeks['house'] = weeks.house.astype(str)
    weeks = weeks.merge(ci[['fy', 'house', 'item', 'd_ari', 'd_nmi', 'top_d_ari', 'top_d_nmi', 'typical',
                            'single_ari_active_mean', 'consensus_ari_active_mean',
                            'single_nmi_active_mean', 'consensus_nmi_active_mean',
                            'top_consensus_ari_active_mean', 'top_consensus_nmi_active_mean']],
                        on=['fy', 'house', 'item'], how='left')
    weeks['ok'] = ((weeks.n_missing == 0) & weeks.n_states.between(MIN_STATES, MAX_STATES)
                   & (weeks.active >= MIN_ACTIVE) & (weeks.noise <= MAX_NOISE)
                   & (weeks.distinct == True) & (weeks.typical == True))  # noqa: E712
    weeks['low_c_pref'] = weeks.n_low_c.between(LOW_MIN, LOW_MAX)
    weeks.to_csv(OUT / 'weeks_all.csv', index=False, encoding='utf-8-sig')

    ok = weeks[weeks.ok].sort_values(['item', 'low_c_pref', 'R', 'week_start'],
                                     ascending=[True, False, False, True])
    summary = []
    for item in ITEMS:
        g = ok[ok['item'] == item]
        n_series = int(weeks[weeks['item'] == item].groupby(['fy', 'house']).ngroups)
        n_typ = int(weeks[(weeks['item'] == item) & (weeks.typical == True)]  # noqa: E712
                    .groupby(['fy', 'house']).ngroups)
        rec = {'item': item, 'main': item in MAIN_ITEMS, 'n_series': n_series, 'n_series_typical': n_typ,
               'n_weeks_ok': len(g), 'n_series_with_ok_week': int(g.groupby(['fy', 'house']).ngroups)}
        if len(g) == 0:
            summary.append(rec)
            continue
        b = g.iloc[0]
        w, desc, d = describe(int(b.fy), b.house, item, b.week_start)
        start = pd.Timestamp(b.week_start)
        tag = f'{item}_{b.house}_FY{int(b.fy)}_{start:%Y%m%d}'.replace('(', '').replace(')', '').replace('・', '')
        w[['dt', 'value', 'raw', 'state', 'c']].rename(columns={'dt': 'datetime', 'raw': 'value_raw',
                                                               'state': 'smoothed_state', 'c': 'confidence'}) \
            .assign(unit=unit_of(item)[0]).to_csv(OUT / f'{tag}.csv', index=False, encoding='utf-8-sig')
        title = (f'{item}  {b.house}号地 FY{int(b.fy)}  {start:%Y-%m-%d}〜{start + pd.Timedelta(days=6):%m-%d}'
                 f'  (100シードのコンセンサス)')
        trial_plot(w, desc, item, title, OUT / f'{tag}.png')
        rec.update({k: (v.item() if hasattr(v, 'item') else v) for k, v in b.to_dict().items()
                    if k not in ('item',)})
        rec.update({'result_dir': d, 'states_desc': desc, 'csv': f'{tag}.csv', 'png': f'{tag}.png',
                    'in_eval_houses': b.house in EVAL_HOUSES,
                    'next3': g.iloc[1:4][['fy', 'house', 'week_start', 'R', 'n_low_c']].to_dict(orient='records')})
        summary.append(rec)
        print(f"{item}: {b.house}号地 FY{int(b.fy)} {b.week_start} 状態{int(b.n_states)} R={b.R:.3f} "
              f"c<0.5={int(b.n_low_c)} 改善上位{b.top_d_ari:.0%}")
    (OUT / 'candidates.json').write_text(json.dumps({'n_series_all': n_all, 'rules': {
        'top_d_ari': [TOP_LO, TOP_HI], 'min_active': MIN_ACTIVE, 'max_noise': MAX_NOISE,
        'n_states': [MIN_STATES, MAX_STATES], 'distinct_ratio': DISTINCT, 'low_c': [LOW_C, LOW_MIN, LOW_MAX]},
        'candidates': summary}, ensure_ascii=False, indent=2, default=str))
    print(f'出力: {OUT}')


if __name__ == '__main__':
    main()
