#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import warnings
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

warnings.filterwarnings('ignore')

# 🌍 日本語フォント設定
sns.set_style('whitegrid')
plt.rcParams['font.family'] = 'Noto Sans CJK JP'
plt.rcParams['axes.unicode_minus'] = False

# ⚙️ 定数定義
STANDBY_STATE_ID = -2
DBSCAN_EPS = 0.4
DBSCAN_MIN_SAMPLES = 3

DISTINCT_COLORS = [
    '#377EB8', '#E41A1C', '#4DAF4A', '#FF7F00', '#984EA3',
    '#00BFC4', '#F781BF', '#A65628', '#F8766D', '#00BA38',
    '#619CFF', '#FFB81C', '#B385FF', '#FF69B4', '#00CED1',
    '#DAA520', '#DC143C', '#008000', '#4169E1', '#FF1493',
]

def load_data_from_folder(timestamp_dir):
    """
    タイムスタンプフォルダ内の各シード（00〜07等）のCSVファイルをロードする
    """
    summary_files = sorted(timestamp_dir.glob('hsmm_state_summary_*.csv'))
    sequence_files = sorted(timestamp_dir.glob('hsmm_state_sequence_*.csv'))
    
    summaries = {}
    sequences = {}
    
    for f in summary_files:
        try:
            parts = f.stem.split('_')
            # hsmm_state_summary_XX_... のXX部分を取得
            seed_id = int(parts[3])
            summaries[seed_id] = pd.read_csv(f)
        except Exception as e:
            print(f"     ⚠️ サマリー読込失敗 ({f.name}): {e}")
            
    for f in sequence_files:
        try:
            parts = f.stem.split('_')
            seed_id = int(parts[3])
            df = pd.read_csv(f)
            # 必要な列のみ保持
            sequences[seed_id] = df[['time_index', 'state']].copy()
        except Exception as e:
            print(f"     ⚠️ 時系列シーケンス読込失敗 ({f.name}): {e}")
            
    return summaries, sequences

def run_dbscan_and_plot(house_id, target_name, summaries, output_dir, eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES):
    """
    DBSCANを実行し、対応表を作成するとともに、クラスタリングの散布図を保存する。
    """
    all_states_list = []
    for seed_id, df in summaries.items():
        if 'state' in df.columns:
            # 待機状態 (state == 0) はDBSCAN除外
            df_active = df[df['state'] != 0].copy()
            df_active['seed'] = seed_id
            all_states_list.append(df_active)
            
    if not all_states_list:
        print("     ❌ 有効な活動状態（state != 0）が見つかりません。")
        return None
        
    df_all_states = pd.concat(all_states_list, ignore_index=True)
    
    # mean_ で始まる消費量列を自動抽出
    consumption_cols = [c for c in df_all_states.columns if c.startswith('mean_')]
    if not consumption_cols:
        print("     ❌ 'mean_' で始まる消費量カラムが見つかりません。")
        return None
    consumption_col = consumption_cols[0]
    
    features_2d = [consumption_col, 'avg_duration_min']
    df_analyze = df_all_states.dropna(subset=features_2d).copy()
    
    if len(df_analyze) == 0:
        print("     ❌ 特徴量が揃っている状態データがありません。")
        return None
        
    # 特徴量の対数変換 + 標準化
    X_scaled = df_analyze[features_2d].copy()
    X_scaled[features_2d[0]] = np.log1p(X_scaled[features_2d[0]])
    scaler_consumption = StandardScaler()
    X_scaled[features_2d[0]] = scaler_consumption.fit_transform(X_scaled[[features_2d[0]]])
    
    X_scaled[features_2d[1]] = np.log1p(X_scaled[features_2d[1]])
    scaler_duration = StandardScaler()
    X_scaled[features_2d[1]] = scaler_duration.fit_transform(X_scaled[[features_2d[1]]])
    
    # DBSCAN
    dbscan_2d = DBSCAN(eps=eps, min_samples=min_samples)
    df_analyze['cluster_id'] = dbscan_2d.fit_predict(X_scaled)
    
    # 対応マッピング表の作成 {seed_id: {original_state: cluster_id}}
    correspondence = {}
    for seed_id in summaries.keys():
        correspondence[seed_id] = {}
        seed_states = df_analyze[df_analyze['seed'] == seed_id].copy()
        for _, row in seed_states.iterrows():
            original_state = int(row['state'])
            cluster_id = int(row['cluster_id'])
            correspondence[seed_id][original_state] = cluster_id
            
    # DBSCANクラスタ散布図のプロット
    unique_clusters = sorted(set(df_analyze['cluster_id']))
    df_analyze['cluster_label'] = df_analyze['cluster_id'].astype(str)
    df_analyze.loc[df_analyze['cluster_id'] == -1, 'cluster_label'] = 'Noise(-1)'
    
    # カラーマップの生成
    noise_color = '#999999'
    color_map = {}
    for cid in unique_clusters:
        if cid == -1:
            color_map['Noise(-1)'] = noise_color
        else:
            color_map[str(cid)] = DISTINCT_COLORS[int(cid) % len(DISTINCT_COLORS)]
            
    fig, ax = plt.subplots(figsize=(14, 8))
    # 各クラスタ・ノイズグループをプロット
    for label, df_group in df_analyze.groupby('cluster_label'):
        color = color_map.get(label, '#999999')
        ax.scatter(df_group[features_2d[0]], df_group[features_2d[1]], 
                   color=color, label=label, alpha=0.8, edgecolors='DarkSlateGrey', linewidths=0.5, s=80)
    # 1. 単位ごとに該当するターゲット項目名をリストとして定義
    l_targets = ["湯消費量", "風呂", "水栓シャワー"]
    mj_targets = ["ガス使用量","熱量(給湯)", "熱量(追い炊き)","熱量(床暖房)", "熱量燃料電池排熱利用", "ガス消費量燃料電池＋熱源機", "ガス消費量（燃料電池＋熱源機）", "ガス消費量熱源機", "ガス消費量燃料電池"]
    
    # 2. リストに含まれるかを if / elif で判定
    if target_name in l_targets:
        unit = "L"
    elif target_name in mj_targets:
        unit = "MJ"
    else:
        unit = "W"  # デフォルト（エアコン、PV、買電など）

    # 軸・タイトルのフォントサイズを25に統一
    ax.set_xlabel(f'平均消費量 ({unit})', fontsize=25)
    ax.set_ylabel('平均継続時間 (分)', fontsize=25)
    ax.tick_params(labelsize=25)
    ax.legend(fontsize=25, title='cluster', title_fontsize=25, bbox_to_anchor=(1.02, 1), loc='upper left')
    # ax.set_title(f'{house_id}号地 - {target_name} DBSCANクラスタリング', fontsize=25) # タイトルは表示しない
    
    plt.tight_layout()
    plot_path = output_dir / f"dbscan_clustering_{house_id}号地_{target_name}.png"
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)
    print(f"     📊 DBSCAN散布図を保存しました: {plot_path.name}")
    
    return correspondence

def run_ensemble_voting(sequences, correspondence, max_time_index=17520):
    """
    シード間の多数決投票および時間平滑化処理を行い、代表状態時系列を作成する。
    """
    mapped_data = {}
    for seed_id, ts_df in sequences.items():
        df_mapped = ts_df.copy()
        if seed_id in correspondence:
            mapping_dict = correspondence[seed_id]
            df_mapped['mapped_state'] = df_mapped['state'].map(mapping_dict)
            # 待機状態(0)は固定で待機状態ID(-2)へマップ
            df_mapped.loc[df_mapped['state'] == 0, 'mapped_state'] = STANDBY_STATE_ID
        else:
            df_mapped['mapped_state'] = df_mapped['state']
            df_mapped.loc[df_mapped['state'] == 0, 'mapped_state'] = STANDBY_STATE_ID
        mapped_data[seed_id] = df_mapped
        
    voting_results = []
    for t in range(max_time_index):
        votes = []
        seed_ids_present = []
        for seed_id, df_mapped in mapped_data.items():
            if t < len(df_mapped):
                state = df_mapped.iloc[t]['mapped_state']
                if not pd.isna(state):
                    votes.append(int(state))
                    seed_ids_present.append(seed_id)
                    
        if votes:
            vote_counts = pd.Series(votes).value_counts()
            most_common_state = int(vote_counts.index[0])
            vote_count = vote_counts.iloc[0]
            confidence = vote_count / len(votes)
        else:
            most_common_state = STANDBY_STATE_ID
            confidence = 0.0
            
        voting_results.append({
            'time_index': t,
            'voted_state': most_common_state,
            'confidence': confidence,
            'num_votes': len(votes),
            'seed_votes': ','.join(map(str, seed_ids_present))
        })
        
    df_voting = pd.DataFrame(voting_results)
    df_voting['smoothed_state'] = df_voting['voted_state'].copy()
    
    # 確信度が低い（0.5未満）部分を前後の状態で時間平滑化
    for t in range(1, len(df_voting) - 1):
        if df_voting.loc[t, 'confidence'] < 0.5:
            prev_state = df_voting.loc[t - 1, 'smoothed_state']
            next_state = df_voting.loc[t + 1, 'smoothed_state']
            if prev_state == next_state:
                df_voting.loc[t, 'smoothed_state'] = prev_state
                
    return df_voting

def plot_and_save_heatmap(df_voting, house_id, target_name, output_dir):
    """
    多数決で統合されたモード系列からカレンダーヒートマップを描画し、保存する。
    """
    cluster_ids = df_voting['smoothed_state'].values
    total_expected = 365 * 48
    
    # サイズ調整
    if len(cluster_ids) != total_expected:
        if len(cluster_ids) < total_expected:
            cluster_ids = np.pad(
                cluster_ids,
                (0, total_expected - len(cluster_ids)),
                mode='constant',
                constant_values=0
            )
        else:
            cluster_ids = cluster_ids[:total_expected]
            
    heatmap = cluster_ids.reshape(365, 48).astype(float)
    unique_clusters = sorted(np.unique(heatmap).astype(int))
    
    from matplotlib import colors as mcolors
    standby_color = (0.93, 0.93, 0.93, 1.0)
    noise_color = (0.6, 0.6, 0.6, 1.0)
    
    selected_colors = []
    for cluster_id in unique_clusters:
        if cluster_id == -2:
            selected_colors.append(standby_color)
        elif cluster_id == -1:
            selected_colors.append(noise_color)
        else:
            color_hex = DISTINCT_COLORS[int(cluster_id) % len(DISTINCT_COLORS)]
            color_rgb = mcolors.hex2color(color_hex)
            selected_colors.append(color_rgb + (1.0,))
            
    custom_cmap = mcolors.ListedColormap(selected_colors)
    heatmap_normalized = np.zeros_like(heatmap)
    for i, cluster_id in enumerate(unique_clusters):
        heatmap_normalized[heatmap == cluster_id] = i
        
    # 🛠️ rc_contextを使用して、フォントサイズ70をヒートマップの描画内限定で適用します。
    # これにより、DBSCAN散布図など他のプロットのデフォルトフォントサイズ（レイアウト）に影響を与えません。
    with plt.rc_context(rc={'font.size': 70}):
        fig, ax = plt.subplots(figsize=(40, 30))
        time_labels = [f"{h:02d}:{m:02d}" for h in range(24) for m in [0, 30]]
        im = ax.imshow(heatmap_normalized, cmap=custom_cmap, aspect='auto', interpolation='nearest')
        
        # 🛠️ 要件：横軸の時間表示間隔を2時間（4ステップ）間隔にし、フォントサイズを70にする
        ax.set_xticks(range(0, 48, 4))
        ax.set_xticklabels(time_labels[::4], rotation=45, ha='right', fontsize=70)
        
        # 🛠️ 要件：縦軸のフォントサイズも70にする
        start_date = pd.Timestamp('2024-04-01')
        day_ticks = np.arange(0, 365, 30)
        date_labels = []
        for day_idx in day_ticks:
            current_date = start_date + pd.Timedelta(days=day_idx)
            date_labels.append(current_date.strftime('%m-%d'))
        ax.set_yticks(day_ticks)
        ax.set_yticklabels(date_labels, fontsize=70)
        
        ax.set_xticks([i - 0.5 for i in range(49)], minor=True)
        ax.set_yticks([i - 0.5 for i in range(366)], minor=True)
        ax.grid(which='minor', color='white', linestyle='-', linewidth=0.5, alpha=0.3)
        
        # 🛠️ 要件：カラーバーの軸フォントサイズも70にする
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('状態ID（-2:待機, -1:ノイズ, 0以上:DBSCANクラスタ）', fontsize=70)
        
        tick_positions = np.arange(len(unique_clusters))
        tick_labels = [str(cid) for cid in unique_clusters]
        cbar.set_ticks(tick_positions)
        cbar.set_ticklabels(tick_labels, fontsize=70)
        
        plt.tight_layout()
        heatmap_path = output_dir / f"heatmap_state_{house_id}号地_{target_name}.png"
        fig.savefig(heatmap_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"     🎨 ヒートマップ図を保存しました: {heatmap_path.name}")

def main():
    base_dir = Path('/home/ioroi/H/HDP-HSMM_trialver/result/大林新星和不動産')
    nmax = 20
    
    # 🛠️ すべての号地に対して実行
    house_dirs = sorted([d for d in base_dir.iterdir() if d.is_dir() and d.name.endswith('号地')])
    print(f"🔍 探索対象ディレクトリ: {base_dir}")
    print(f"🏠 検出された号地数: {len(house_dirs)}")
    
    for house_dir in house_dirs:
        try:
            house_id = int(house_dir.name.replace('号地', ''))
        except ValueError:
            continue
            
        print(f"\n==========================================")
        print(f"🏠 処理開始: {house_dir.name} (ID: {house_id})")
        print(f"==========================================")
        
        # ターゲットディレクトリの走査
        target_dirs = sorted([d for d in house_dir.iterdir() if d.is_dir()])
        
        for target_dir in target_dirs:
            target_name = target_dir.name
            nmax_dir = target_dir / "nmax_exploration" / f"Nmax{nmax}"
            
            # HDP-HSMM の出力フォルダがある場合のみ処理
            if not nmax_dir.exists():
                continue
                
            print(f"\n   🎯 項目: {target_name}")
            
            # 各タイムスタンプディレクトリを走査
            timestamp_dirs = sorted([d for d in nmax_dir.iterdir() if d.is_dir()])
            
            if not timestamp_dirs:
                print("      ⚠️ タイムスタンプディレクトリが見つかりません。")
                continue
                
            for timestamp_dir in timestamp_dirs:
                print(f"      📂 タイムスタンプフォルダ: {timestamp_dir.name}")
                
                # シードデータのロード
                summaries, sequences = load_data_from_folder(timestamp_dir)
                
                if not summaries or not sequences:
                    print("         ⚠️ 必要な CSV ファイル（summary または sequence）が見つかりません。")
                    continue
                    
                print(f"         ✓ ロード完了: サマリー={len(summaries)}シード, シーケンス={len(sequences)}シード")
                
                # 1. DBSCANクラスタリング & 散布図保存
                print("         📝 DBSCANクラスタリング実行中...")
                correspondence = run_dbscan_and_plot(
                    house_id=house_id,
                    target_name=target_name,
                    summaries=summaries,
                    output_dir=timestamp_dir,
                    eps=DBSCAN_EPS,
                    min_samples=DBSCAN_MIN_SAMPLES
                )
                
                if not correspondence:
                    print("         ❌ クラスタ対応表の作成に失敗しました。")
                    continue
                    
                # 2. 多数決投票と時間平滑化
                print("         📝 多数決投票と平滑化を実行中...")
                df_voting = run_ensemble_voting(sequences, correspondence)
                
                # 3. モード系列CSV保存
                csv_filename = f"ensemble_states_{house_id}号地_{target_name}_Nmax{nmax}.csv"
                csv_path = timestamp_dir / csv_filename
                df_voting.to_csv(csv_path, index=False, encoding='utf-8-sig')
                print(f"         💾 モード系列CSVを保存しました: {csv_filename}")
                
                # 4. ヒートマップ描画・保存
                plot_and_save_heatmap(df_voting, house_id, target_name, timestamp_dir)

if __name__ == '__main__':
    main()
