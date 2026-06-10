#!/usr/bin/env python3
"""
計算進行状況の確認と再開ポイント検出スクリプト
"""

from pathlib import Path
import pandas as pd
from datetime import datetime

# 設定
house_maker = "大林新星和不動産"
ANALYSIS_TARGETS = [
    {'name': '水栓シャワー', 'column': '湯消費量（水栓・シャワー）'},
]
NMAX_VALUES = [20]
NUM_SEEDS = 8
TARGET_HOUSES = [
    '80',
    '81', '82', '83', '84', '85',
    '92', '93', '95', '96', '97', '98', '99', '100',
    '115', '116', '117', '118', '119',
    '121', '122', '123', '124', '125', '126', '127',
    '148', '149', '150', '151', '152', '153', '154', '155', '156', '157', '158', '159', '160',
    '169', '170', '171', '172', '173', '174', '175', '176'
]

result_root = Path("/home/ioroi/H/HDP-HSMM_trialver/result")

print("="*80)
print("【計算進行状況確認】")
print("="*80)
print()

for target_info in ANALYSIS_TARGETS:
    target_name = target_info['name']
    print(f"\n分析対象: 【{target_name}】")
    print(f"{'─'*80}")
    
    completed_houses = []
    incomplete_houses = []
    not_started_houses = []
    
    for house_number in TARGET_HOUSES:
        result_dir = (
            result_root 
            / house_maker 
            / f"{house_number}号地" 
            / target_name 
            / "nmax_exploration"
        )
        
        completed_all_nmax = True
        completed_nmax = []
        
        for nmax in NMAX_VALUES:
            nmax_dir = result_dir / f"Nmax{nmax}"
            
            if not nmax_dir.exists():
                completed_all_nmax = False
                continue
            
            # 各Nmax下の最新実行を検出
            timestamp_dirs = list(nmax_dir.glob("*"))
            if not timestamp_dirs:
                completed_all_nmax = False
                continue
            
            # 最新のタイムスタンプを取得
            latest_dir = max(timestamp_dirs, key=lambda p: p.stat().st_mtime)
            
            # 8シード分のファイルが揃っているか確認
            state_summary_files = list(latest_dir.glob("hsmm_state_summary_*.csv"))
            completed_seeds = len(state_summary_files)
            
            if completed_seeds < NUM_SEEDS:
                completed_all_nmax = False
                latest_ts = latest_dir.name
                print(f"  ⚠️ {house_number}号地 - Nmax{nmax}: {completed_seeds}/{NUM_SEEDS} seeds (最後の実行: {latest_ts})")
                incomplete_houses.append((house_number, nmax, completed_seeds))
            else:
                completed_nmax.append(nmax)
        
        if completed_all_nmax and completed_nmax:
            completed_houses.append(house_number)
    
    # 未開始の住宅を抽出
    for house_number in TARGET_HOUSES:
        result_dir = (
            result_root 
            / house_maker 
            / f"{house_number}号地" 
            / target_name 
            / "nmax_exploration"
        )
        if not result_dir.exists():
            not_started_houses.append(house_number)
    
    print()
    print(f"✅ 完了: {len(completed_houses)}/{len(TARGET_HOUSES)} 号地")
    if completed_houses:
        print(f"   {', '.join(completed_houses[-5:])}" + (" ..." if len(completed_houses) > 5 else ""))
    
    print(f"⚠️  未完了: {len(incomplete_houses)} 件")
    print(f"❌ 未開始: {len(not_started_houses)}/{len(TARGET_HOUSES)} 号地")
    
    if incomplete_houses:
        print()
        print("【未完了の詳細】")
        for house, nmax, seeds in incomplete_houses[:10]:
            print(f"  • {house}号地 - Nmax{nmax}: {seeds}/{NUM_SEEDS} seeds 完了")
    
    if not_started_houses:
        print()
        print(f"【未開始の住宅】")
        print(f"  {', '.join(not_started_houses[:10])}")
        if len(not_started_houses) > 10:
            print(f"  ... ほか {len(not_started_houses) - 10} 件")

print()
print("="*80)
print("【推奨アクション】")
print("="*80)
if incomplete_houses:
    first_incomplete = incomplete_houses[0]
    print(f"• 最初の未完了: {first_incomplete[0]}号地 - Nmax{first_incomplete[1]} ({first_incomplete[2]}/{NUM_SEEDS} seeds)")
    print(f"• 再開コマンド: python3 hdphsmm_nmax_multi_final.py")
    print()
    print("【備考】")
    print("• スクリプトは前回の実行状態を自動検出し、未完了の住宅から自動再開します")
    print("• または、以下で特定の住宅から再開できます：")
    print("  - hdphsmm_nmax_multi_final.py内の TARGET_HOUSES を編集")
    print("  - または、TARGET_HOUSES_RESUME を追加して部分実行")
else:
    print("✅ すべての計算が完了しました！")

print()
