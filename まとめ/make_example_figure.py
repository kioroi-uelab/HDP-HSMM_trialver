#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
論文の図 3（推定例、案 B）: 154 号地・食洗機・FY2022、週 2022-12-05〜12-11
（論文側の依頼 paper/plans/handoff/270101_request_example_figure.md）

(a) 1 年分のヒートマップ（コンセンサスの状態、上が 2022 年 4 月）。選んだ週を枠で囲む
(b) 選んだ週の拡大: 波形（平均出力 W = Wh/30min × 2、線の下を状態の色で塗る）、状態の帯（Consensus）、c_t

書式は図 1（paper/fig/source/make_pipeline.py）に合わせる: Times New Roman 7 pt、mathtext stix、svg.fonttype none、
線 0.5 pt、行の名前は軸の左に右寄せ。推定結果は読むだけで変えない。
入力は example_final_154.py（コミット ac5205d）と同じ読み方（example_series.year_frame）。

実行:
  cd ~/H/HDP-HSMM_trialver/まとめ
  ../hsmm_env/bin/python3 make_example_figure.py
出力: まとめ/example_series/figure/example_state.svg / example_state.png（600 dpi）/ example_state_check.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

import example_candidates as ec
import example_series as es

HERE = Path(__file__).resolve().parent
OUT = HERE / 'example_series' / 'figure'
FY, HOUSE, ITEM = 2022, '154', '食洗機'
WEEK = pd.Timestamp('2022-12-05')

for f in ['times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf']:  # Linux 側に無いので Windows のフォントを使う
    p = Path('/mnt/c/Windows/Fonts') / f
    if p.exists():
        font_manager.fontManager.addfont(str(p))
plt.rcParams.update({
    'font.family': 'Times New Roman', 'font.size': 7, 'mathtext.fontset': 'stix',
    'svg.fonttype': 'none', 'axes.linewidth': 0.5,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2, 'ytick.major.size': 2,
    'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5,
})
INK, INK2 = '#191919', '#666666'
STANDBY, NOISE, MISSING = '#efefef', '#9c9c9c', '#ffffff'
CONS = ['#257de0', '#f47230']
MM = 1 / 25.4
W, H = 81, 95
L, R = 14.5, 77.0  # 軸の左右（mm）


def load():
    raw = pd.read_csv(ec.DATA_ROOT / f'{HOUSE}号地' / f'{HOUSE}_30Min.csv', usecols=['日時', ITEM])
    raw['日時'] = pd.to_datetime(raw['日時'])
    raw = raw.drop_duplicates('日時').set_index('日時')
    y, d = es.year_frame(FY, HOUSE, ITEM, raw)
    m = es.series_metrics(y, ITEM)
    st = m.pop('_st')
    return y, d, m, st


def codes(states, missing, major):
    c = np.full(len(states), 2)  # 2 = 待機
    for i, k in enumerate(major):
        c[states == k] = i  # 0, 1 = 状態 1, 2
    c[states == es.NOISE] = 3
    c[(states != es.STANDBY) & (states != es.NOISE) & ~np.isin(states, major)] = 3
    c[missing] = 4
    return c


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    y, d, m, st = load()
    major = m['major']
    assert len(major) == 2
    s = y.state.to_numpy()
    cmap = ListedColormap(CONS + [STANDBY, NOISE, MISSING])
    nday = len(y) // 48

    fig = plt.figure(figsize=(W * MM, H * MM))

    def ax_at(x0, y0, x1, y1):
        return fig.add_axes([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H])

    # ---------------- (a) ----------------
    A0, A1 = 47.5, 87.0
    ax = ax_at(L, A0, R, A1)
    ax.imshow(codes(s, y.missing.to_numpy(), major).reshape(nday, 48), cmap=cmap, vmin=-0.5, vmax=4.5,
              aspect='auto', interpolation='nearest', extent=[0, 24, nday, 0])
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xlabel('Time of day (h)', labelpad=1.5, color=INK)
    d0 = y.day.iloc[0]
    months = pd.date_range(d0, periods=12, freq='MS')
    ax.set_yticks([(mo - d0).days for mo in months], minor=True)
    lab_months = [mo for mo in months if mo.month in (4, 7, 10, 1)]
    ax.set_yticks([(mo - d0).days for mo in lab_months])
    ax.set_yticklabels([mo.strftime('%b') for mo in lab_months])
    ax.tick_params(which='minor', length=1.2, width=0.5)
    ax.tick_params(colors=INK)
    wi = (WEEK - d0).days
    ax.add_patch(Rectangle((0, wi), 24, 7, fill=False, ec=INK, lw=0.8, zorder=5, clip_on=False))
    ax.text(24.4, wi + 3.5, '(b)', ha='left', va='center', color=INK)
    fig.text(1.0 / W, 93.8 / H, '(a)', ha='left', va='top', fontsize=8, color=INK)
    # 凡例（上に 1 行）
    x0 = 24.0
    for c, lab in [(CONS[0], 'State 1'), (CONS[1], 'State 2'), (STANDBY, 'Standby')]:
        fig.patches.append(Rectangle((x0 / W, 88.9 / H), 2.4 / W, 2.4 / H, transform=fig.transFigure,
                                     fc=c, ec=INK2 if c == STANDBY else 'none', lw=0.3))
        fig.text((x0 + 3.2) / W, 90.1 / H, lab, ha='left', va='center', color=INK)
        x0 += 16.0

    # ---------------- (b) ----------------
    w = y[(y.dt >= WEEK) & (y.dt < WEEK + pd.Timedelta(days=7))].reset_index(drop=True)
    assert len(w) == 336
    t = np.arange(337) * 0.5  # 時間（h）
    v = np.clip(w.value.to_numpy(), 0, None)  # W（負の値は無い。念のため 0 で切る）
    ws = w.state.to_numpy()
    wc = w.c.to_numpy()
    fig.text(1.0 / W, 38.6 / H, '(b)', ha='left', va='top', fontsize=8, color=INK)

    ap = ax_at(L, 24.0, R, 36.5)   # 波形
    ab = ax_at(L, 20.2, R, 22.9)   # 状態の帯
    acx = ax_at(L, 10.0, R, 18.8)  # c_t
    for i, k in enumerate(major):  # 線の下を状態の色で塗る
        mk = ws == k
        ap.bar(t[:-1][mk], v[mk], width=0.5, align='edge', color=CONS[i], lw=0, zorder=2)
    ap.step(t, np.r_[v, v[-1]], where='post', color=INK, lw=0.5, zorder=3)
    ap.set_ylim(0, max(520, v.max() * 1.05))
    ap.set_yticks([0, 300])
    ap.set_ylabel('Power (W)', labelpad=2, color=INK)
    for k2 in range(8):
        for a in (ap, ab, acx):
            a.axvline(24 * k2, color=INK2, lw=0.3, zorder=1)
    for sp in ('top', 'right'):
        ap.spines[sp].set_visible(False)

    wcode = codes(ws, w.missing.to_numpy(), major)
    ab.imshow(wcode[None, :], cmap=cmap, vmin=-0.5, vmax=4.5, aspect='auto', interpolation='nearest',
              extent=[0, 168, 0, 1])
    ab.set_yticks([])
    fig.text((L - 1.2) / W, 21.55 / H, 'Consensus', ha='right', va='center', color=INK)

    low = wc < 0.5
    # 待機の時刻は c_t = 1 なので、棒にすると段全体が灰色の塊になる。灰色の階段線にし、0.5 未満のコマだけ黒い棒にする
    acx.step(t, np.r_[wc, wc[-1]], where='post', color=NOISE, lw=0.5, zorder=2)
    acx.bar(t[:-1][low], wc[low], width=0.5, align='edge', color=INK, lw=0, zorder=3)
    acx.axhline(0.5, color=INK, lw=0.5, ls=(0, (2, 1.5)), zorder=4)
    acx.set_ylim(0, 1.05)
    acx.set_yticks([])
    acx.text(168.8, 0.5, '0.5', ha='left', va='center', color=INK2, clip_on=False)
    fig.text((L - 1.2) / W, 14.4 / H, 'Vote share\n' + r'($c_t$)', ha='right', va='center', color=INK,
             linespacing=1.0)
    for a in (ap, ab, acx):
        a.set_xlim(0, 168)
        a.tick_params(colors=INK)
    for a in (ap, ab):
        a.set_xticks([])
    days = pd.date_range(WEEK, periods=7, freq='D')
    acx.set_xticks([12 + 24 * i for i in range(7)])
    acx.set_xticklabels([f'{dd:%a} {dd.day}' for dd in days])
    acx.tick_params(axis='x', length=0)
    acx.set_xlabel('December', labelpad=1.5, color=INK)

    fig.savefig(OUT / 'example_state.svg', dpi=600)
    fig.savefig(OUT / 'example_state.png', dpi=600)
    plt.close(fig)

    # ---------------- 確認した値 ----------------
    rl = ec.run_lengths(s)
    act = s != es.STANDBY
    chk = {
        'result_dir': d, 'n_days': nday, 'n_slots': int(len(y)), 'n_missing': int(y.missing.sum()),
        'n_noise': int((s == es.NOISE).sum()), 'active_share_year': float(act.mean()),
        'states': [{'label': i + 1, 'state_id': int(k), 'mean_W': st[k]['mean'], 'mean_duration_min': st[k]['dur_min'],
                    'n_slots': int((s == k).sum()), 'n_runs': len(rl[int(k)])} for i, k in enumerate(major)],
        'week_c_mean': float(wc.mean()),
        'week_low_c': [{'datetime': str(w.dt[i]), 'c': float(wc[i]), 'state': int(ws[i])} for i in np.flatnonzero(low)],
        'week_n_slots': int(len(w)), 'week_n_missing': int(w.missing.sum()), 'week_n_noise': int((ws == es.NOISE).sum()),
        'week_max_W': float(v.max()),
    }
    # 運転時刻の移り変わり: 日ごとに、状態 2（運転の本体）の最初のコマの時刻。夜（20〜24 時）か夜中（0〜8 時）か
    # 日付の区切りの影響を除くため、12 時〜翌 12 時を 1 つの「晩」とみなす
    k2 = major[1]
    y2 = y.assign(night=(y.dt - pd.Timedelta(hours=12)).dt.normalize())
    rows = []
    for nday_, g in y2.groupby('night'):
        g = g[g.state == k2]
        if g.empty:
            continue
        h0 = g.dt.iloc[0]
        rows.append({'night': str(nday_.date()), 'first_run': str(h0)})
    runs = pd.DataFrame(rows)
    runs['hour'] = pd.to_datetime(runs.first_run).dt.hour
    runs['type'] = np.where(runs.hour >= 20, 'evening_20_24', np.where(runs.hour < 9, 'late_night_0_9', 'other'))
    runs['month'] = pd.to_datetime(runs.night).dt.to_period('M').astype(str)
    chk['run_type_by_month'] = runs.groupby(['month', 'type']).size().unstack(fill_value=0).to_dict(orient='index')
    runs.to_csv(OUT / 'example_state_runs.csv', index=False, encoding='utf-8-sig')
    (OUT / 'example_state_check.json').write_text(json.dumps(chk, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: v for k, v in chk.items() if k != 'run_type_by_month'}, ensure_ascii=False, indent=1, default=str))
    print(pd.DataFrame(chk['run_type_by_month']).T.to_string())


if __name__ == '__main__':
    main()
