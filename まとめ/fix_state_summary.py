"""
state_summary の state=0 を修正するスクリプト

訓練データに state=0 が割り当てられた場合、
その state=0 を別の番号に改番し、
新たに state=0 行を追加（mean=0.0）する。
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# 設定
BASE_RESULT_DIR = Path('/home/ioroi/H/HDP-HSMM_trialver/result/大林新星和不動産')
NMAX_VALUES = [8, 10, 12, 15, 20]
# 拡張版: 100 / 115-127 / 171-176 を対象に state=0 を追加
TARGET_HOUSES = [
    '100',
    '115', '116', '117', '118', '119',
    '121', '122', '123', '124', '125', '126', '127',
    '171', '172', '173', '174', '175', '176'
]

def fix_state_summary(df_original):
    """
    state_summary を修正：
    - state=0 が存在しない場合は追加
    - state=0 が mean=0.0 でない場合（訓練データに出現）、改番
    - 最終的に state=0 行を確保（mean=0.0）
    """
    df = df_original.copy()
    modified = False
    
    # state=0 が存在するか確認
    if 0 not in df['state'].values:
        # state=0 が存在しない場合は、新たに追加
        new_row = {
            'state': 0,
            'n_points': 0,
            'n_segments': 0,
            'avg_duration_min': 0.0,
            'mean_湯消費量（風呂）': 0.0
        }
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df = df.sort_values('state').reset_index(drop=True)
        modified = True
    else:
        # state=0 の mean を確認
        state_0_row = df[df['state'] == 0].iloc[0]
        
        if state_0_row['mean_湯消費量（風呂）'] != 0.0:
            # state=0 が mean != 0.0 の場合、改番が必要
            # 訓練データに出現した state=0 を max_state+1 に改番
            max_state = df['state'].max()
            new_state_id = max_state + 1
            
            print(f"    🔄 state=0 を改番: mean={state_0_row['mean_湯消費量（風呂）']:.2f}L → state={new_state_id}")
            
            # state=0 を新しい番号に改番
            df.loc[df['state'] == 0, 'state'] = new_state_id
            
            # 新しい state=0 行を追加（0値領域マーカー）
            new_row = {
                'state': 0,
                'n_points': 0,
                'n_segments': 0,
                'avg_duration_min': 0.0,
                'mean_湯消費量（風呂）': 0.0
            }
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            df = df.sort_values('state').reset_index(drop=True)
            modified = True
    
    return df, modified

# メイン処理
print("=" * 80)
print("state_summary ファイルの修正を開始")
print("=" * 80)
print()

total_fixed = 0
total_processed = 0

for house_num in TARGET_HOUSES:
    print(f"\n【{house_num}号地】")
    
    nmax_exploration_base = BASE_RESULT_DIR / f'{house_num}号地' / 'nmax_exploration'
    
    if not nmax_exploration_base.exists():
        print(f"  ⚠️ フォルダが見つかりません")
        continue
    
    for nmax in NMAX_VALUES:
        nmax_folder = nmax_exploration_base / f'Nmax{nmax}'
        
        if not nmax_folder.exists():
            continue
        
        # 全てのタイムスタンプフォルダを取得
        timestamp_dirs = sorted(
            [d for d in nmax_folder.iterdir() if d.is_dir()],
            key=lambda p: p.name
        )
        
        if not timestamp_dirs:
            continue
        
        # 各タイムスタンプフォルダを処理
        for timestamp_dir in timestamp_dirs:
            # state_summary ファイルを取得
            state_summary_files = sorted(timestamp_dir.glob('hsmm_state_summary_*.csv'))
            
            if not state_summary_files:
                continue
            
            print(f"  Nmax={nmax} [{timestamp_dir.name}]: {len(state_summary_files)} ファイル処理中...")
        
        fixed_count = 0
        for state_summary_file in state_summary_files:
            total_processed += 1
            
            # 修正前の内容を読み込み
            df = pd.read_csv(state_summary_file)
            
            # 修正実行
            df_fixed, is_fixed = fix_state_summary(df)
            
            if is_fixed:
                fixed_count += 1
                total_fixed += 1
                
                # 修正版を上書き保存
                df_fixed.to_csv(state_summary_file, index=False, encoding='utf-8-sig')
        
        if fixed_count > 0:
            print(f"    ✅ {fixed_count}/{len(state_summary_files)} ファイルを修正")
        else:
            print(f"    ℹ️ 修正が必要なファイルなし")

print()
print("=" * 80)
print(f"修正完了")
print(f"  合計処理: {total_processed} ファイル")
print(f"  修正あり: {total_fixed} ファイル")
print("=" * 80)
