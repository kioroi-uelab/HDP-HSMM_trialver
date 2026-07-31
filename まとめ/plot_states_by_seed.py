#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import warnings
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# 🌍 日本語フォント設定
sns.set_style('whitegrid')
plt.rcParams['font.family'] = 'Noto Sans CJK JP'
plt.rcParams['axes.unicode_minus'] = False

def load_data_from_folder(timestamp_dir):
    """
    タイムスタンプフォルダ内の各シード（00〜07等）のCSVファイルをロードする
    """
    summary_files = sorted(timestamp_dir.glob('hsmm_state_summary_*.csv'))
    
    summaries = {}
    for f in summary_files:
        try:
            parts = f.stem.split('_')
            # hsmm_state_summary_XX_... のXX部分を取得
            seed_id = int(parts[3])
            summaries[seed_id] = pd.read_csv(f)
        except Exception as e:
            print(f"     ⚠️ サマリー読込失敗 ({f.name}): {e}")
            
    return summaries

def process_and_plot_seeds(house_id, target_name, summaries, output_dir):
    """
    シードごとにステートデータをプロットし、生値（Raw values）の散布図を表示する。
    """
    # 🌍 全シードのデータを通して、横軸と縦軸の最小値・最大値を計算する
    all_x = []
    all_y = []
    
    for seed_id in sorted(summaries.keys()):
        df = summaries[seed_id]
        if 'state' not in df.columns:
            continue
        df_seed = df[df['state'] != 0].copy()
        if len(df_seed) == 0:
            continue
            
        consumption_cols = [c for c in df_seed.columns if c.startswith('mean_')]
        if not consumption_cols:
            continue
        consumption_col = consumption_cols[0]
        
        df_seed = df_seed.dropna(subset=[consumption_col, 'avg_duration_min'])
        if len(df_seed) > 0:
            all_x.extend(df_seed[consumption_col].tolist())
            all_y.extend(df_seed['avg_duration_min'].tolist())
            
    if all_x and all_y:
        x_min, x_max = min(all_x), max(all_x)
        y_min, y_max = min(all_y), max(all_y)
        
        # 余裕を持たせるためのマージン（5%）
        x_margin = (x_max - x_min) * 0.05 if x_max != x_min else 1.0
        y_margin = (y_max - y_min) * 0.05 if y_max != y_min else 1.0
        
        xlim = (x_min - x_margin, x_max + x_margin)
        ylim = (y_min - y_margin, y_max + y_margin)
    else:
        xlim, ylim = None, None

    for seed_id in sorted(summaries.keys()):
        df = summaries[seed_id]
        if 'state' not in df.columns:
            continue
            
        # 待機状態 (state == 0) は除外
        df_seed = df[df['state'] != 0].copy()
        if len(df_seed) == 0:
            print(f"     ⚠️ シード {seed_id:02d}: プロットするデータがありません。")
            continue
            
        # mean_ で始まる消費量列を自動抽出
        consumption_cols = [c for c in df_seed.columns if c.startswith('mean_')]
        if not consumption_cols:
            print(f"     ❌ シード {seed_id:02d}: 'mean_' で始まる消費量カラムが見つかりません。")
            continue
        consumption_col = consumption_cols[0]
        
        features_2d = [consumption_col, 'avg_duration_min']
        df_seed = df_seed.dropna(subset=features_2d).copy()
        
        if len(df_seed) == 0:
            print(f"     ⚠️ シード {seed_id:02d}: 特徴量が揃っている状態データがありません。")
            continue
            
        fig, ax = plt.subplots(figsize=(6, 6))
        
        # 単位の判定
        l_targets = ["湯消費量", "風呂", "水栓シャワー"]
        mj_targets = ["ガス使用量","熱量(給湯)", "熱量(追い炊き)","熱量(床暖房)", "熱量燃料電池排熱利用", "ガス消費量燃料電池＋熱源機", "ガス消費量（燃料電池＋熱源機）", "ガス消費量熱源機", "ガス消費量燃料電池"]
        if target_name in l_targets:
            unit = "L"
        elif target_name in mj_targets:
            unit = "MJ"
        else:
            unit = "W"
            
        # 生値（Raw values）のプロット
        ax.scatter(df_seed[features_2d[0]], df_seed[features_2d[1]], 
                   color='#377EB8', alpha=0.8, edgecolors='DarkSlateGrey', linewidths=0.8, s=120)
        
        # 🌍 横軸と縦軸の目盛り幅を全シードで統一
        if xlim:
            ax.set_xlim(xlim)
        if ylim:
            ax.set_ylim(ylim)
            
        # ax.set_title(f'{house_id}号地 - {target_name} - シード {seed_id:02d} ステート分布', fontsize=16, fontweight='bold')
        ax.set_xlabel(f'平均消費量 ({unit})', fontsize=25)
        ax.set_ylabel('平均継続時間 (分)', fontsize=25)
        ax.tick_params(labelsize=20)
        
        plt.tight_layout()
        
        # 画像保存
        plot_path = output_dir / f"state_distribution_{house_id}号地_{target_name}_seed_{seed_id:02d}.png"
        fig.savefig(plot_path, dpi=300)
        plt.close(fig)
        print(f"     📊 散布図を保存しました (Seed {seed_id:02d}): {plot_path.name}")

def main():
    base_dir = Path('/home/ioroi/H/HDP-HSMM_trialver/result/大林新星和不動産')
    nmax = 20
    
    # 80号地の風呂項目に限定
    target_houses = [80]
    target_items = ["風呂"]
    
    house_dirs = [base_dir / f"{h}号地" for h in target_houses]
    print(f"🔍 探索対象ディレクトリ: {base_dir}")
    
    for house_dir in house_dirs:
        if not house_dir.exists():
            print(f"⚠️ ディレクトリが存在しません: {house_dir}")
            continue
            
        try:
            house_id = int(house_dir.name.replace('号地', ''))
        except ValueError:
            continue
            
        print(f"\n==========================================")
        print(f"🏠 処理開始: {house_dir.name} (ID: {house_id})")
        print(f"==========================================")
        
        for target_name in target_items:
            target_dir = house_dir / target_name
            if not target_dir.exists():
                print(f"⚠️ ディレクトリが存在しません: {target_dir}")
                continue
                
            nmax_dir = target_dir / "nmax_exploration" / f"Nmax{nmax}"
            if not nmax_dir.exists():
                print(f"⚠️ Nmaxディレクトリが存在しません: {nmax_dir}")
                continue
                
            print(f"\n   🎯 項目: {target_name}")
            timestamp_dirs = sorted([d for d in nmax_dir.iterdir() if d.is_dir()])
            
            if not timestamp_dirs:
                print("      ⚠️ タイムスタンプディレクトリが見つかりません。")
                continue
                
            for timestamp_dir in timestamp_dirs:
                print(f"      📂 タイムスタンプフォルダ: {timestamp_dir.name}")
                
                # シードデータのロード
                summaries = load_data_from_folder(timestamp_dir)
                
                if not summaries:
                    print("         ⚠️ 必要な CSV ファイル（summary）が見つかりません。")
                    continue
                    
                print(f"         ✓ ロード完了: サマリー={len(summaries)}シード")
                
                # プロット作成処理
                process_and_plot_seeds(
                    house_id=house_id,
                    target_name=target_name,
                    summaries=summaries,
                    output_dir=timestamp_dir
                )

if __name__ == '__main__':
    main()
