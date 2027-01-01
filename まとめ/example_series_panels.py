#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
推定例の候補世帯（アンケートのある 117・154・118・82 号地）について、
候補の 10 項目の既存の DBSCAN 散布図・状態ヒートマップを世帯ごとに 1 枚に並べる（GROWI 日記での検討用）。
各図の題に、example_series.py の条件（S1〜S7）を満たしたかと主な値を添える。

既存の PNG（result_seed100/.../dbscan_clustering_*.png, heatmap_state_*.png）を並べるだけで、推定結果は変えない。
注意: 既存の散布図の電力の軸は、生データ（Wh/30min）のまま「W」と書かれている（2 倍していない）。

実行:
  cd ~/H/HDP-HSMM_trialver/まとめ
  ../hsmm_env/bin/python3 example_series_panels.py
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

plt.rcParams['font.family'] = 'Noto Sans CJK JP'

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / 'example_series' / 'panels'
HOUSES = [('117', 2025), ('154', 2025), ('118', 2024), ('82', 2025)]
ITEMS = ['熱量(給湯)', '熱量(追い炊き)', '水栓・シャワー', '風呂', 'エアコン_LD', 'エアコン_寝室',
         '熱量(床暖房)', 'キッチン', '食洗機', '洗濯機']
CONDS = ['S1_typical', 'S2_states', 'S3_repeat', 'S4_season', 'S5_standby', 'S6_missing', 'S7_not_eval']


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ser = pd.read_csv(HERE / 'example_series' / 'series_all.csv', dtype={'house': str})
    for house, fy in HOUSES:
        base = REPO / 'result_seed100' / f'大林新星和不動産_FY{fy}' / f'{house}号地'
        for kind, prefix, figsize in [('scatter', 'dbscan_clustering', (35, 11)), ('heatmap', 'heatmap_state', (35, 14))]:
            fig, axes = plt.subplots(2, 5, figsize=figsize)
            for ax, item in zip(axes.ravel(), ITEMS):
                ax.axis('off')
                dirs = sorted((base / item / 'nmax_exploration' / 'Nmax20').glob('*'))
                png = dirs[-1] / f'{prefix}_{house}号地_{item}.png' if dirs else None
                r = ser[(ser.fy == fy) & (ser.house == house) & (ser['item'] == item)]
                if png is None or not png.exists() or r.empty:
                    ax.set_title(f'{item}\n結果なし', fontsize=17)
                    continue
                with Image.open(png) as im:  # 元の PNG は 5,000 px 級で重いので縮小してから並べる
                    im = im.convert('RGB')
                    im.thumbnail((1400, 1400))
                    ax.imshow(np.asarray(im))
                r = r.iloc[0]
                failed = [c.split('_')[0] for c in CONDS if not r[c]]
                mark = '条件○' if not failed else '条件×（' + '・'.join(failed) + '）'
                ax.set_title(f"{item}　{mark}\n主な状態{int(r.n_major)} / 待機{r.standby:.0%} / "
                             f"R_year {r.R_year:.2f} / 改善 上位{r.top_d_ari:.0%}", fontsize=16)
            fig.suptitle(f'FY{fy} {house}号地　100シードのコンセンサス（DBSCAN eps=0.25, min_samples=30）'
                         f'{"散布図" if kind == "scatter" else "状態ヒートマップ"}', fontsize=22)
            fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=4)
            path = OUT / f'{kind}_FY{fy}_{house}号地.png'
            fig.savefig(path, dpi=90)
            plt.close(fig)
            print(path)


if __name__ == '__main__':
    main()
