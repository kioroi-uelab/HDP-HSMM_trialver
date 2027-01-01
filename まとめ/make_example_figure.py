#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
論文の図 3（推定例、案 B）: 154 号地・食洗機・FY2022、週 2022-12-05〜12-11
（論文側の依頼 paper/plans/handoff/270101_request_example_figure.md）

(a) 1 年分のヒートマップ（コンセンサスの状態、上が 2022 年 4 月）。選んだ週を枠で囲む
(b) 選んだ週の拡大: 波形（平均出力 W = Wh/30min × 2、線の下を状態の色で塗る）、状態の帯（Consensus）、c_t
(c) 100 試行の状態（待機以外）を 1 点ずつ重ねた散布図。色は本番の DBSCAN（ε = 0.25、min_samples = 30）の割り当て
    （論文側の依頼 270101_request_example_scatter.md で追加。(a)・(b) は描き方を変えず 38 mm 上にずらしただけ）

書式は図 1（paper/fig/source/make_pipeline.py）に合わせる: Times New Roman 7 pt、mathtext stix、svg.fonttype none、
線 0.5 pt、行の名前は軸の左に右寄せ。推定結果は読むだけで変えない。
入力は example_final_154.py（コミット ac5205d）と同じ読み方（example_series.year_frame）。

実行:
  cd ~/H/HDP-HSMM_trialver/まとめ
  ../hsmm_env/bin/python3 make_example_figure.py
出力: まとめ/example_series/figure/example_state.svg / example_state.png（600 dpi）/ example_state_check.json
      / example_state_scatter_points.csv。(c) を足す前の版は example_state_v1_ab.svg / .png（手でコピー）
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

import matplotlib.ticker
from sklearn.cluster import DBSCAN

import dbscan_param_grid as g
import example_candidates as ec
import example_series as es

HERE = Path(__file__).resolve().parent
OUT = HERE / 'example_series' / 'figure'
FY, HOUSE, ITEM = 2022, '154', '食洗機'
WEEK = pd.Timestamp('2022-12-05')
EPS, MIN_SAMPLES_FRAC = 0.25, 0.3  # 本番の DBSCAN
NOISE_LABEL_XY = (30, 3)  # (c) の "Noise" の位置（分, W）。点を見て決める

for f in ['times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf']:  # Linux 側に無いので Windows のフォントを使う
    p = Path('/mnt/c/Windows/Fonts') / f
    if p.exists():
        font_manager.fontManager.addfont(str(p))
# dbscan_param_grid → run_state_matching_dbscan が import 時に seaborn のスタイルを設定するので、既定に戻してから書式を決める
matplotlib.rcdefaults()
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
W, DY = 81, 38.1  # (c) の分だけ (a)・(b) を上にずらす（mm）。600 dpi でちょうど 900 px になる値にし、v1 と画素をそろえる
H = 95 + DY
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


def scatter_points():
    """本番の DBSCAN（ε = 0.25、min_samples = 試行数 × 0.3）を dbscan_param_grid.py と同じ関数でやり直し、
    試行ごとの状態（待機以外）1 つを 1 行にした表を返す。特徴量は hsmm_state_summary の
    mean_<列>（状態に入ったコマの log1p(Wh/30min) の平均を expm1 で戻した値）と avg_duration_min（状態の連の平均長さ、分）。
    クラスタ番号は ensemble_states の smoothed_state と同じ番号（0 = 状態 1、1 = 状態 2）。"""
    d = g.seed100_dir(FY, HOUSE, ITEM)
    summ, seqs = g.rsm.load_data_from_folder(d)
    df, X = g.build_features(summ)
    n = len(summ)
    ms = round(MIN_SAMPLES_FRAC * n)
    lab = DBSCAN(eps=EPS, min_samples=ms).fit_predict(X)
    col = [c for c in df.columns if c.startswith('mean_')][0]
    df = df.assign(cluster=lab, mean_W=df[col] * 2)
    # 本番の ensemble_states と同じ投票結果になるか確かめる
    corr = g.correspondence_from_labels(df, lab, list(seqs))
    v = g.rsm.run_ensemble_voting(seqs, corr, max_time_index=max(len(x) for x in seqs.values()))
    e = pd.read_csv(next(d.glob('ensemble_states_*.csv')))
    same = float((v.smoothed_state.to_numpy() == e.smoothed_state.to_numpy()).mean())
    # 参考: 同じ試行・状態のコマの生データの算術平均（W）。図 3 本文の値（コンセンサス後のコマの算術平均）と比べるため
    raw = pd.read_csv(ec.DATA_ROOT / f'{HOUSE}号地' / f'{HOUSE}_30Min.csv', usecols=['日時', ITEM])
    raw['日時'] = pd.to_datetime(raw['日時'])
    raw = raw.drop_duplicates('日時').set_index('日時')[ITEM]
    yv = raw.reindex(pd.date_range(f'{FY}-04-01', f'{FY + 1}-03-31 23:30', freq='30min')).fillna(0).to_numpy()
    arith = []
    for sd, stt in zip(df.seed, df.state):
        sq = seqs[int(sd)].state.to_numpy()
        arith.append(float(yv[sq == stt].mean() * 2))
    df['arith_mean_W'] = arith
    return d, df, n, ms, same


def plot_c(fig, ax_at, major):
    d, df, n, ms, same = scatter_points()
    df.drop(columns=[c for c in df.columns if c.startswith('mean_') and c != 'mean_W']).to_csv(
        OUT / 'example_state_scatter_points.csv', index=False, encoding='utf-8-sig')
    fig.text(1.0 / W, 37.8 / H, '(c)', ha='left', va='top', fontsize=8, color=INK)
    ac = ax_at(L, 9.0, R, 34.0, dy=0)
    ac.set_xscale('log')
    ac.set_yscale('log')
    for k in (0, 1):
        q = df[df.cluster == k]
        ac.scatter(q.avg_duration_min, q.mean_W, s=6, c=CONS[k], alpha=0.55, lw=0, rasterized=True, zorder=3)
    q = df[df.cluster == -1]
    ac.scatter(q.avg_duration_min, q.mean_W, s=6, marker='x', c=NOISE, lw=0.5, rasterized=True, zorder=2)
    ac.set_xlim(25, 200)
    ac.set_ylim(1, 1000)
    xt = [30, 50, 100, 200]
    ac.set_xticks(xt)
    ac.set_xticklabels([str(x) for x in xt])
    ac.set_yticks([1, 10, 100, 1000])
    ac.set_yticklabels(['1', '10', '100', '1000'])
    ac.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ac.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ac.tick_params(which='minor', length=1.2, width=0.5)
    ac.tick_params(colors=INK)
    for sp in ('top', 'right'):
        ac.spines[sp].set_visible(False)
    ac.set_xlabel('Mean duration (min)', labelpad=1.5, color=INK)
    ac.set_ylabel('Mean power (W)', labelpad=2, color=INK)
    # 直接の名前（クラスタの中央値の右に置く）
    for k, lab in ((0, 'State 1'), (1, 'State 2')):
        q = df[df.cluster == k]
        ac.text(q.avg_duration_min.max() * 1.15, q.mean_W.median(), lab, ha='left', va='center', color=CONS[k])
    q = df[df.cluster == -1]
    if len(q):
        ac.text(NOISE_LABEL_XY[0], NOISE_LABEL_XY[1], 'Noise', ha='left', va='center', color=INK2)

    out = {'result_dir': str(d), 'n_seeds_valid': n, 'min_samples': ms, 'eps': EPS,
           'n_points': int(len(df)), 'voting_matches_production': same, 'clusters': []}
    for k in (0, 1, -1):
        q = df[df.cluster == k]
        out['clusters'].append({
            'cluster': k, 'label': {0: 'State 1', 1: 'State 2', -1: 'Noise'}[k], 'n_points': int(len(q)),
            'n_seeds': int(q.seed.nunique()), 'seed_share': float(q.seed.nunique() / n),
            'mean_W_median': float(q.mean_W.median()), 'mean_W_mean': float(q.mean_W.mean()),
            'duration_median': float(q.avg_duration_min.median()), 'duration_mean': float(q.avg_duration_min.mean()),
            'arith_mean_W_median': float(q.arith_mean_W.median()),
            'mean_W_range': [float(q.mean_W.min()), float(q.mean_W.max())],
            'duration_range': [float(q.avg_duration_min.min()), float(q.avg_duration_min.max())],
        })
    out['points_per_seed'] = {int(a): int(b) for a, b in df.groupby('seed').size().value_counts().sort_index().items()}
    return out


def adjacency(s, major):
    """コンセンサスの系列で、状態 1 の連の前後のコマが何か（状態 2 / 待機 / その他）を数える"""
    k1, k2 = major
    runs = ec.run_lengths(s)  # 使うのは連の数の確かめだけ
    cnt = {'prev_state2': 0, 'next_state2': 0, 'both_state2': 0, 'isolated': 0, 'n_runs': 0}
    i, N = 0, len(s)
    while i < N:
        if s[i] != k1:
            i += 1
            continue
        j = i
        while j < N and s[j] == k1:
            j += 1
        p = s[i - 1] if i > 0 else es.STANDBY
        nx = s[j] if j < N else es.STANDBY
        cnt['n_runs'] += 1
        cnt['prev_state2'] += int(p == k2)
        cnt['next_state2'] += int(nx == k2)
        cnt['both_state2'] += int(p == k2 and nx == k2)
        cnt['isolated'] += int(p != k2 and nx != k2)
        i = j
    assert cnt['n_runs'] == len(runs[int(k1)])
    return cnt


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    y, d, m, st = load()
    major = m['major']
    assert len(major) == 2
    s = y.state.to_numpy()
    cmap = ListedColormap(CONS + [STANDBY, NOISE, MISSING])
    nday = len(y) // 48

    fig = plt.figure(figsize=(W * MM, H * MM))

    def ax_at(x0, y0, x1, y1, dy=DY):  # (a)・(b) は v1 の座標のまま DY だけ上にずらす
        return fig.add_axes([x0 / W, (y0 + dy) / H, (x1 - x0) / W, (y1 - y0) / H])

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
    fig.text(1.0 / W, (93.8 + DY) / H, '(a)', ha='left', va='top', fontsize=8, color=INK)
    # 凡例（上に 1 行）
    x0 = 24.0
    for c, lab in [(CONS[0], 'State 1'), (CONS[1], 'State 2'), (STANDBY, 'Standby')]:
        fig.patches.append(Rectangle((x0 / W, (88.9 + DY) / H), 2.4 / W, 2.4 / H, transform=fig.transFigure,
                                     fc=c, ec=INK2 if c == STANDBY else 'none', lw=0.3))
        fig.text((x0 + 3.2) / W, (90.1 + DY) / H, lab, ha='left', va='center', color=INK)
        x0 += 16.0

    # ---------------- (b) ----------------
    w = y[(y.dt >= WEEK) & (y.dt < WEEK + pd.Timedelta(days=7))].reset_index(drop=True)
    assert len(w) == 336
    t = np.arange(337) * 0.5  # 時間（h）
    v = np.clip(w.value.to_numpy(), 0, None)  # W（負の値は無い。念のため 0 で切る）
    ws = w.state.to_numpy()
    wc = w.c.to_numpy()
    fig.text(1.0 / W, (38.6 + DY) / H, '(b)', ha='left', va='top', fontsize=8, color=INK)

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
    fig.text((L - 1.2) / W, (21.55 + DY) / H, 'Consensus', ha='right', va='center', color=INK)

    low = wc < 0.5
    # 待機の時刻は c_t = 1 なので、棒にすると段全体が灰色の塊になる。灰色の階段線にし、0.5 未満のコマだけ黒い棒にする
    acx.step(t, np.r_[wc, wc[-1]], where='post', color=NOISE, lw=0.5, zorder=2)
    acx.bar(t[:-1][low], wc[low], width=0.5, align='edge', color=INK, lw=0, zorder=3)
    acx.axhline(0.5, color=INK, lw=0.5, ls=(0, (2, 1.5)), zorder=4)
    acx.set_ylim(0, 1.05)
    acx.set_yticks([])
    acx.text(168.8, 0.5, '0.5', ha='left', va='center', color=INK2, clip_on=False)
    fig.text((L - 1.2) / W, (14.4 + DY) / H, 'Vote share\n' + r'($c_t$)', ha='right', va='center', color=INK,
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

    # ---------------- (c) ----------------
    sc = plot_c(fig, ax_at, major)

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
        'scatter': sc,
        'state1_adjacency': adjacency(s, major),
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
