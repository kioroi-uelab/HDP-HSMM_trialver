#!/usr/bin/env python3
"""
実行中の計算進行状況をモニタリング
"""

import subprocess
import time
from pathlib import Path
from datetime import datetime

result_root = Path("/home/ioroi/H/HDP-HSMM_trialver/result/大林新星和不動産")

def check_process():
    """計算プロセスが実行中か確認"""
    try:
        result = subprocess.run(
            ["ps", "aux"],
            capture_output=True,
            text=True
        )
        return "hdphsmm_nmax_multi_final.py" in result.stdout
    except:
        return False

def get_latest_results():
    """最新の計算結果を取得"""
    latest_house = None
    latest_time = None
    latest_files = []
    
    for house_dir in result_root.glob("*号地"):
        for target_dir in house_dir.glob("*"):
            if not target_dir.is_dir() or target_dir.name == 'result':
                continue
            
            nmax_dir = target_dir / "nmax_exploration" / "Nmax20"
            if not nmax_dir.exists():
                continue
            
            for ts_dir in nmax_dir.glob("*"):
                if not ts_dir.is_dir():
                    continue
                
                mod_time = ts_dir.stat().st_mtime
                files = list(ts_dir.glob("hsmm_state_summary_*.csv"))
                
                if mod_time > (latest_time or 0):
                    latest_time = mod_time
                    latest_house = f"{house_dir.name} - {target_dir.name}"
                    latest_files = files
    
    return latest_house, latest_time, latest_files

def print_status():
    """進行状況を表示"""
    is_running = check_process()
    latest_house, latest_time, latest_files = get_latest_results()
    
    print("\n" + "="*80)
    print(f"【計算進行状況】 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    if is_running:
        print("✅ 計算実行中")
    else:
        print("❌ 計算停止中")
    
    if latest_house:
        print(f"\n📍 最後の計算結果:")
        print(f"   対象: {latest_house}")
        if latest_time:
            last_time = datetime.fromtimestamp(latest_time)
            print(f"   最終更新: {last_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"   ファイル数: {len(latest_files)}/8 seeds")
        
        if len(latest_files) == 8:
            print(f"   状態: ✅ 完了")
        else:
            print(f"   状態: ⚠️  進行中")
    
    print("\n📊 ログファイル:")
    print("   /tmp/hdphsmm_run.log")
    print("\n最新ログ出力:")
    try:
        result = subprocess.run(
            ["tail", "-20", "/tmp/hdphsmm_run.log"],
            capture_output=True,
            text=True,
            timeout=5
        )
        for line in result.stdout.split('\n')[-10:]:
            if line.strip():
                print(f"   {line}")
    except:
        print("   (ログ読み込み中...)")
    
    print("\n" + "="*80 + "\n")

if __name__ == "__main__":
    print_status()
