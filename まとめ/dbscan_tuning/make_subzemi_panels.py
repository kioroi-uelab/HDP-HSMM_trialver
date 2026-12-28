#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
本番DBSCAN（eps=0.25, min_samples=シード数の30%）の散布図・ヒートマップを、
代表項目ごとに並べて1枚にまとめる（サブゼミ資料用）。

実行:
  cd ~/H/HDP-HSMM_trialver/まとめ
  ../hsmm_env/bin/python3 dbscan_tuning/make_subzemi_panels.py --fy 2024 --house 80
"""
import argparse
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

plt.rcParams['font.family'] = 'Noto Sans CJK JP'

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
ITEMS = [('風呂', '間欠'), ('食洗機', '間欠'), ('洗濯機', '間欠'), ('電子レンジ', '間欠'),
         ('冷蔵庫', '連続'), ('照明_LD', '連続'), ('エアコン_LD', '中間'), ('トイレ1F', '中間')]
EPS, MIN_SAMPLES_FRAC = 0.25, 0.3

# 指標（クラスタ数・ノイズ率）は dbscan_param_grid.py と同じ計算をその場で行う
_spec = importlib.util.spec_from_file_location('grid', HERE.parent / 'dbscan_param_grid.py')
grid = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(grid)


def metrics(ts_dir):
    summaries, sequences = grid.rsm.load_data_from_folder(ts_dir)
    df_all, X = grid.build_features(summaries)
    if X is None:
        return None
    n = len(summaries)
    return grid.evaluate(df_all, X, sequences, EPS, max(2, int(round(MIN_SAMPLES_FRAC * n))), n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fy', type=int, default=2024)
    ap.add_argument('--house', default='80')
    ap.add_argument('--out-dir', default=str(HERE / 'subzemi'))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    base = REPO / 'result_seed100' / f'大林新星和不動産_FY{args.fy}' / f'{args.house}号地'
    ts_dirs = {item: sorted((base / item / 'nmax_exploration' / 'Nmax20').glob('*'))[-1] for item, _ in ITEMS}
    mets = {item: metrics(d) for item, d in ts_dirs.items()}
    for kind, prefix, ncols, figsize in [('scatter', 'dbscan_clustering', 4, (28, 10)),
                                         ('heatmap', 'heatmap_state', 4, (28, 13))]:
        fig, axes = plt.subplots(2, ncols, figsize=figsize)
        for ax, (item, typ) in zip(axes.ravel(), ITEMS):
            ax.imshow(mpimg.imread(ts_dirs[item] / f'{prefix}_{args.house}号地_{item}.png'))
            ax.axis('off')
            m = mets[item]
            sub = ''
            if m:
                sub = (f"\nクラスタ{m['n_clusters']} / 点ノイズ{m['noise_point_ratio']:.0%}"
                       f" / 時間ノイズ{m['noise_time_ratio_active']:.0%}")
            ax.set_title(f'{item}（{typ}）{sub}', fontsize=17)
        fig.suptitle(f'FY{args.fy} {args.house}号地　DBSCAN（eps=0.25, min_samples=30/100シード）'
                     f'{"散布図" if kind == "scatter" else "ヒートマップ"}', fontsize=22)
        fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=4)
        path = out / f'{kind}_FY{args.fy}_{args.house}号地.png'
        fig.savefig(path, dpi=110)
        plt.close(fig)
        print(path)


if __name__ == '__main__':
    main()
