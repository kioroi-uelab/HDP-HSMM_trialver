#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ヒアリングとの照合用に、項目ごとに全世帯の 1 年分のヒートマップを並べた一覧図と、世帯 × 項目の要約表を作る
（論文側の依頼 paper/plans/handoff/270101_request_interview_heatmaps.md）。論文には載せない著者の照合用。

- 推定結果: 本番 100 シードのコンセンサス（result_seed100、ensemble_states の smoothed_state）。読むだけで変えない
- 年度: FY2022。FY2022 の結果が無い世帯は、いちばん近い年度（同じ距離なら FY2023。ヒアリングの 2022 年 12 月に
  時期が近いため）
- 色: 状態の番号は系列ごとに通年の平均消費量の小さい順（状態 1 = 青、2 = オレンジ、3 = 緑、4 = 黄、5 以上は図 1 の色）。
  待機 #efefef、ノイズ #9c9c9c、欠測（生データ NaN・時刻の抜け）白、
  計測の停止（meter_outage/outage_periods.csv の judge = outage、項目の系統 HEMS / GAS が同じもの）の日は薄い赤で 1 日を塗る
- 評価用 6 世帯は見出しに * を付ける

実行:
  cd ~/H/HDP-HSMM_trialver/まとめ
  ../hsmm_env/bin/python3 interview_heatmaps.py
出力: まとめ/interview_heatmaps/（gitignore）
  heatmaps_<項目>.png（200 dpi）、summary.csv、missing_series.csv、summary.json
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
from matplotlib.patches import Patch

import example_candidates as ec
import example_series as es
import meter_outage as mo

HERE = Path(__file__).resolve().parent
OUT = HERE / 'interview_heatmaps'
ITEMS = ['食洗機', '風呂', '熱量(床暖房)', 'エアコン_LD', 'エアコン_寝室']
TARGET_FY = 2022
FY_ORDER = [2022, 2023, 2021, 2024, 2025]  # 近い順（同じ距離なら後の年度）
STATE_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600',            # 図 2 の状態 1〜4
                '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']            # 5 以上: 図 1 の RAW の続き
EXTRA_COLOR = '#444444'  # 9 番目以降（出たら要約に書く）
STANDBY_C, NOISE_C, MISSING_C, OUTAGE_C = '#efefef', '#9c9c9c', '#ffffff', '#f4b6b6'
SUMMER = [6, 7, 8, 9]
NCOL = 6

for name in ['Noto Sans CJK JP', 'IPAexGothic', 'IPAGothic']:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams['font.family'] = name
        break
plt.rcParams['axes.unicode_minus'] = False


def has_result(fy, house, item):
    d = ec.item_dir(fy, house, item)
    return d is not None and any(d.glob('ensemble_states_*.csv')) and (d / 'hsmm_state_sequence_all.csv').exists()


def all_houses():
    hs = set()
    for fy in ec.YEARS:
        base = ec.RESULT / f'大林新星和不動産_FY{fy}'
        hs |= {p.name.replace('号地', '') for p in base.glob('*号地') if p.is_dir()}
    return sorted(hs, key=int)


def outage_days():
    """(house, system) → 停止の日の集合（judge = outage の期間だけ）"""
    per = pd.read_csv(HERE / 'meter_outage' / 'outage_periods.csv', dtype={'house': str})
    per = per[per.judge == 'outage']
    out = {}
    for r in per.itertuples():
        days = pd.date_range(r.start, r.end, freq='D')
        out.setdefault((r.house, r.system), set()).update(days)
    return out


def analyse(y, item, house, fy, odays):
    s = y.state.to_numpy()
    st = ec.state_table(pd.DataFrame({'state': s, 'value': y.value.to_numpy()}))
    order = sorted(st, key=lambda k: st[k]['mean'])  # 平均消費量の小さい順 → 状態 1, 2, ...
    rank = {k: i for i, k in enumerate(order)}
    nday = len(y) // 48
    days = y.day.to_numpy()[::48]
    od = np.isin(days, np.array(sorted(odays), dtype='datetime64[ns]')) if odays else np.zeros(nday, bool)
    # 色の番号: 0..K-1 = 状態、K = 待機、K+1 = ノイズ、K+2 = 欠測、K+3 = 停止
    K = len(STATE_COLORS) + 1
    code = np.full(len(s), K)
    for k, i in rank.items():
        code[s == k] = min(i, K - 1)
    code[s == es.NOISE] = K + 1
    code[y.missing.to_numpy()] = K + 2
    code = code.reshape(nday, 48)
    code[od, :] = K + 3

    act = s != es.STANDBY
    yy = y.assign(act=act)
    hrs = yy.groupby('hour').act.sum()
    mon = yy.groupby('month').act.sum()
    starts = int((act[1:] & ~act[:-1]).sum() + act[0])
    act_days = int(yy.groupby('day').act.any().sum())
    unit, f = ec.unit_of(item)
    if unit == 'W':  # 要約は計測値の単位（Wh/30min）で書く
        unit, f = 'Wh/30min', 2.0
    desc = '; '.join(f'{rank[k] + 1}: {st[k]["mean"] / (f if unit == "Wh/30min" else 1):.3g} {unit}・{st[k]["dur_min"]:.0f}分'
                     for k in order)
    summer = yy[yy.month.isin(SUMMER)]
    rec = {
        'house': house, 'item': item, 'fy': fy, 'fy_substituted': fy != TARGET_FY,
        'eval_house': house in ec.EVAL_HOUSES,
        'n_states': len(order),
        'active_share': float(act.mean()),
        'noise_share_of_active': float((s == es.NOISE).sum() / max(act.sum(), 1)),
        'outage_days': int(od.sum()),
        'missing_share': float(y.missing.mean()),
        'peak_hours': ec.hour_ranges(hrs[hrs >= 0.5 * hrs.max()].index.tolist()) if hrs.max() > 0 else '',
        'peak_months': ' '.join(str(m) for m in [4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3]
                                if mon.max() > 0 and mon.get(m, 0) >= 0.5 * mon.max()),
        'peak_hour_max': int(hrs.idxmax()) if hrs.max() > 0 else np.nan,
        'peak_month_max': int(mon.idxmax()) if mon.max() > 0 else np.nan,
        'active_days': act_days,
        'runs_per_active_day': starts / act_days if act_days else np.nan,
        'summer_missing_share': float(summer.missing.mean()),
        'summer_active_slots': int(summer.act.sum()),
        'summer_active_days': int(summer.groupby('day').act.any().sum()),
        'states': desc,
    }
    return code, rec


def draw(item, panels):
    n = len(panels)
    nrow = int(np.ceil(n / NCOL))
    fig, axes = plt.subplots(nrow, NCOL, figsize=(NCOL * 2.35, nrow * 2.05 + 0.6), squeeze=False)
    K = len(STATE_COLORS) + 1
    cmap = ListedColormap(STATE_COLORS + [EXTRA_COLOR, STANDBY_C, NOISE_C, MISSING_C, OUTAGE_C])
    max_states = max((p['rec']['n_states'] for p in panels), default=0)
    for ax in axes.ravel():
        ax.axis('off')
    for ax, p in zip(axes.ravel(), panels):
        ax.axis('on')
        code, rec = p['code'], p['rec']
        nday = code.shape[0]
        ax.imshow(code, cmap=cmap, vmin=-0.5, vmax=K + 3.5, aspect='auto', interpolation='nearest',
                  extent=[0, 24, nday, 0])
        d0 = pd.Timestamp(f'{rec["fy"]}-04-01')
        ticks = [pd.Timestamp(f'{rec["fy"] + (m < 4)}-{m:02d}-01') for m in (4, 7, 10, 1)]
        ax.set_yticks([(t - d0).days for t in ticks])
        ax.set_yticklabels(['4月', '7月', '10月', '1月'], fontsize=6)
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.set_xticklabels(['0', '6', '12', '18', '24'], fontsize=6)
        ax.tick_params(length=1.5, pad=1)
        mark = '*' if rec['eval_house'] else ''
        fy_txt = f'FY{rec["fy"]}' + ('（代替）' if rec['fy_substituted'] else '')
        extra = f' 停止{rec["outage_days"]}日' if rec['outage_days'] else ''
        ax.set_title(f'{mark}{rec["house"]}号地 {fy_txt}  状態{rec["n_states"]}{extra}', fontsize=7, pad=2,
                     color='#c00000' if rec['fy_substituted'] else 'black')
    handles = [Patch(fc=STATE_COLORS[i], label=f'状態{i + 1}') for i in range(min(max_states, len(STATE_COLORS)))]
    if max_states > len(STATE_COLORS):
        handles.append(Patch(fc=EXTRA_COLOR, label=f'状態{len(STATE_COLORS) + 1}以上'))
    handles += [Patch(fc=STANDBY_C, ec='#999999', lw=0.5, label='待機'), Patch(fc=NOISE_C, label='ノイズ'),
                Patch(fc=MISSING_C, ec='#999999', lw=0.5, label='欠測'), Patch(fc=OUTAGE_C, label='計測の停止（1日）')]
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 1 - 0.05 / (nrow * 2.05 + 0.6)))
    fig.suptitle(f'{item}（コンセンサスの状態。横軸 時刻、縦軸 日付 上が4月。状態は平均消費量の小さい順。'
                 f'* = 評価用世帯、赤い見出し = FY2022 が無く近い年度で代替）', fontsize=9,
                 y=1 - 0.01 / (nrow * 2.05 + 0.6), va='top')
    fig.tight_layout(rect=[0, 0, 1, 1 - 0.55 / (nrow * 2.05 + 0.6)], h_pad=0.6, w_pad=0.4)
    path = OUT / f'heatmaps_{item}.png'
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    houses = all_houses()
    od_all = outage_days()
    raws = {}
    recs, missing = [], []
    for item in ITEMS:
        panels = []
        col = ec.COLUMN.get(item, item)
        system = mo.system_of_item(item)
        for h in houses:
            fy = next((f for f in FY_ORDER if has_result(f, h, item)), None)
            if fy is None:
                have_dir = any(ec.item_dir(f, h, item) is not None for f in ec.YEARS)
                missing.append({'house': h, 'item': item,
                                'reason': '結果フォルダはあるがコンセンサスが無い' if have_dir else 'どの年度にも結果が無い'})
                continue
            if h not in raws:
                raws[h] = pd.read_csv(ec.DATA_ROOT / f'{h}号地' / f'{h}_30Min.csv')
                raws[h]['日時'] = pd.to_datetime(raws[h]['日時'])
                raws[h] = raws[h].drop_duplicates('日時').set_index('日時')
            raw = raws[h]
            if col not in raw.columns:
                missing.append({'house': h, 'item': item, 'reason': f'生データに列 {col} が無い'})
                continue
            y, d = es.year_frame(fy, h, item, raw[[col]])
            code, rec = analyse(y, item, h, fy, od_all.get((h, system), set()))
            rec['system'] = system
            avail = [f for f in ec.YEARS if has_result(f, h, item)]
            rec['fy_available'] = ' '.join(map(str, avail))
            rec['fy_fuller'] = ''
            if rec['missing_share'] > 0.5:  # データのそろった近い年度（欠測 20 % 以下）を参考に書く。描くのは選んだ年度だけ
                for f in sorted(avail, key=lambda f: (abs(f - TARGET_FY), -f)):
                    full = pd.date_range(f'{f}-04-01', f'{f + 1}-03-31 23:30', freq='30min')
                    if raw[col].reindex(full).isna().mean() <= 0.2:
                        rec['fy_fuller'] = str(f)
                        break
            rec['result_dir'] = d
            recs.append(rec)
            panels.append({'code': code, 'rec': rec})
        p = draw(item, panels)
        print(item, len(panels), p, flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(OUT / 'summary.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(missing).to_csv(OUT / 'missing_series.csv', index=False, encoding='utf-8-sig')
    fh = df[df.item == '熱量(床暖房)']
    summ = {
        'n_houses_total': len(houses), 'houses': houses,
        'per_item': {it: {'n_series': int((df.item == it).sum()),
                          'fy_counts': {int(k): int(v) for k, v in df[df.item == it].fy.value_counts().sort_index().items()},
                          'n_eval': int(df[(df.item == it) & df.eval_house].shape[0]),
                          'n_with_outage': int(((df.item == it) & (df.outage_days > 0)).sum()),
                          'max_states': int(df[df.item == it].n_states.max())}
                     for it in ITEMS},
        'floorheat_summer': {
            'n_series': int(len(fh)),
            'any_summer_active': int((fh.summer_active_slots > 0).sum()),
            'summer_active_days_ge5': int((fh.summer_active_days >= 5).sum()),
            'summer_active_days_ge20': int((fh.summer_active_days >= 20).sum()),
            'summer_covered': int((fh.summer_missing_share <= 0.5).sum()),
            'summer_covered_any_active': int(((fh.summer_missing_share <= 0.5) & (fh.summer_active_slots > 0)).sum()),
            'summer_covered_days_ge5': int(((fh.summer_missing_share <= 0.5) & (fh.summer_active_days >= 5)).sum()),
            'summer_covered_days_ge20': int(((fh.summer_missing_share <= 0.5) & (fh.summer_active_days >= 20)).sum()),
        },
        'n_missing_series': len(missing),
        'n_missing_gt50': {it: int(((df.item == it) & (df.missing_share > 0.5)).sum()) for it in ITEMS},
    }
    (OUT / 'summary.json').write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
