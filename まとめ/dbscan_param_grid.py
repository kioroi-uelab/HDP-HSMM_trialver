#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
100シードのHDP-HSMM結果に対する DBSCAN パラメータ（eps, min_samples）の総当たり評価。

方針（2026-12-22 決定）:
  - 全項目で共通の eps / min_samples を1組だけ使う
  - min_samples はシード数に比例させる（= 「X%以上のシードで再現された状態」をモードとみなす）
  - eps は性質の異なる代表項目（間欠・連続・中間）× 複数住宅 × 全年度で評価して決める

特徴量の作り方・対応付け・多数決は run_state_matching_dbscan.py と同じ処理を使う
（クラスタリングだけをここで行い、図やCSVは各結果フォルダに書かない）。

出力（--out-dir、既定: まとめ/dbscan_tuning/）:
  grid_items.csv    項目 × 設定ごとの指標
  grid_summary.csv  設定ごとの集計（全体・項目タイプ別）

実行:
  cd ~/H/HDP-HSMM_trialver/まとめ
  ../hsmm_env/bin/python3 dbscan_param_grid.py
"""
import argparse
import importlib.util
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

# run_state_matching_dbscan.py の読み込み・多数決処理をそのまま使う
_spec = importlib.util.spec_from_file_location("rsm", HERE / "run_state_matching_dbscan.py")
rsm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rsm)

HOUSE_MAKER = "大林新星和不動産"
NMAX = 20

ITEM_TYPES = {
    '風呂': '間欠', '食洗機': '間欠', '洗濯機': '間欠',
    '冷蔵庫': '連続', '照明_LD': '連続', "SM'": '連続',
    'エアコン_LD': '中間', 'トイレ1F': '中間',
}
HOUSES = ['80', '84', '124', '115', '155', '170']
YEARS = [2021, 2022, 2023, 2024, 2025]

EPS_VALUES = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4]
# min_samples = シード数（成功シード数）× 割合。0.375 は 8シード時の 3/8 に相当
MIN_SAMPLES_FRACS = [0.2, 0.3, 0.375, 0.5]


def seed100_dir(fy, house, item):
    base = REPO / "result_seed100" / f"{HOUSE_MAKER}_FY{fy}" / f"{house}号地" / item / "nmax_exploration" / f"Nmax{NMAX}"
    dirs = sorted(p for p in base.glob("*") if p.is_dir()) if base.exists() else []
    return dirs[-1] if dirs else None


def seed8_dir(fy, house, item):
    root = REPO / "result" / HOUSE_MAKER if fy == 2024 else REPO / f"result_{HOUSE_MAKER}_FY{fy}"
    base = root / f"{house}号地" / item / "nmax_exploration" / f"Nmax{NMAX}"
    dirs = sorted(p for p in base.glob("*") if p.is_dir()) if base.exists() else []
    return dirs[-1] if dirs else None


def build_features(summaries):
    """run_state_matching_dbscan.run_dbscan_and_plot と同じ特徴量（log1p + 項目内で標準化）"""
    frames = []
    for seed_id, df in summaries.items():
        if 'state' in df.columns:
            d = df[df['state'] != 0].copy()
            d['seed'] = seed_id
            frames.append(d)
    if not frames:
        return None, None
    df_all = pd.concat(frames, ignore_index=True)
    cols = [c for c in df_all.columns if c.startswith('mean_')]
    if not cols:
        return None, None
    feats = [cols[0], 'avg_duration_min']
    df_all = df_all.dropna(subset=feats).reset_index(drop=True)
    if len(df_all) == 0:
        return None, None
    X = np.column_stack([
        StandardScaler().fit_transform(np.log1p(df_all[[f]].values)).ravel() for f in feats
    ])
    return df_all, X


def correspondence_from_labels(df_all, labels, seed_ids):
    corr = {s: {} for s in seed_ids}
    for seed, state, lab in zip(df_all['seed'].values, df_all['state'].values, labels):
        corr[int(seed)][int(state)] = int(lab)
    return corr


def evaluate(df_all, X, sequences, eps, min_samples, n_seeds):
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    clusters = sorted(set(labels) - {-1})
    noise_ratio = float((labels == -1).mean())
    # 各クラスタが何割のシードに現れるか（モードの再現性）
    coverage = [df_all.loc[labels == c, 'seed'].nunique() / n_seeds for c in clusters]

    row = {
        'n_clusters': len(clusters),
        'noise_point_ratio': noise_ratio,
        'collapsed': int(len(clusters) <= 1),
        'min_cluster_seed_coverage': min(coverage) if coverage else np.nan,
    }
    if sequences:
        corr = correspondence_from_labels(df_all, labels, list(sequences.keys()))
        max_t = max(len(s) for s in sequences.values())
        v = rsm.run_ensemble_voting(sequences, corr, max_time_index=max_t)
        active = v['voted_state'] != rsm.STANDBY_STATE_ID
        row['mean_confidence_active'] = float(v.loc[active, 'confidence'].mean()) if active.any() else np.nan
        row['noise_time_ratio_active'] = float((v.loc[active, 'smoothed_state'] == -1).mean()) if active.any() else np.nan
        row['n_modes_in_sequence'] = int(v.loc[active & (v['smoothed_state'] >= 0), 'smoothed_state'].nunique())
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=str(HERE / 'dbscan_tuning'))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    t0 = time.time()
    targets = list(itertools.product(YEARS, HOUSES, ITEM_TYPES))
    for i, (fy, house, item) in enumerate(targets, 1):
        d100 = seed100_dir(fy, house, item)
        if d100 is None:
            print(f"[{i}/{len(targets)}] FY{fy} {house}号地 {item}: 100シード結果なし → スキップ", flush=True)
            continue
        summaries, sequences = rsm.load_data_from_folder(d100)
        df_all, X = build_features(summaries)
        if X is None:
            continue
        n_seeds = len(summaries)
        n_points = int(pd.read_csv(sorted(d100.glob('hsmm_state_summary_*.csv'))[0])
                       .query('state != 0')['n_points'].sum())

        # 参照: 8シード結果を前回の設定（eps=0.4, min_samples=3）でクラスタリングしたときのクラスタ数
        ref8 = np.nan
        d8 = seed8_dir(fy, house, item)
        if d8 is not None:
            s8, _ = rsm.load_data_from_folder(d8)
            df8, X8 = build_features(s8)
            if X8 is not None:
                ref8 = len(set(DBSCAN(eps=0.4, min_samples=3).fit_predict(X8)) - {-1})

        for eps, frac in itertools.product(EPS_VALUES, MIN_SAMPLES_FRACS):
            ms = max(2, int(round(frac * n_seeds)))
            r = evaluate(df_all, X, sequences, eps, ms, n_seeds)
            r.update({'fy': fy, 'house': house, 'item': item, 'item_type': ITEM_TYPES[item],
                      'n_seeds': n_seeds, 'train_points': n_points, 'n_state_points': len(X),
                      'eps': eps, 'min_samples_frac': frac, 'min_samples': ms, 'ref8_clusters': ref8})
            rows.append(r)
        print(f"[{i}/{len(targets)}] FY{fy} {house}号地 {item} 完了 ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'grid_items.csv', index=False, encoding='utf-8-sig')

    def summarize(g):
        return pd.Series({
            'n_items': len(g),
            'collapsed_rate': g['collapsed'].mean(),
            'median_clusters': g['n_clusters'].median(),
            'median_ref8_clusters': g['ref8_clusters'].median(),
            'median_abs_diff_vs_ref8': (g['n_clusters'] - g['ref8_clusters']).abs().median(),
            'median_noise_point_ratio': g['noise_point_ratio'].median(),
            'p90_noise_point_ratio': g['noise_point_ratio'].quantile(0.9),
            'median_noise_time_ratio': g['noise_time_ratio_active'].median(),
            'mean_confidence_active': g['mean_confidence_active'].mean(),
        })

    keys = ['eps', 'min_samples_frac']
    overall = df.groupby(keys).apply(summarize).reset_index()
    overall.insert(0, 'item_type', '全体')
    by_type = df.groupby(['item_type'] + keys).apply(summarize).reset_index()
    summary = pd.concat([overall, by_type], ignore_index=True)
    summary.to_csv(out_dir / 'grid_summary.csv', index=False, encoding='utf-8-sig')

    pd.set_option('display.width', 250)
    print(overall.round(3).to_string(index=False))
    print(f"\n出力: {out_dir}")


if __name__ == '__main__':
    main()
