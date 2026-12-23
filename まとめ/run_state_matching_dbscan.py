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

# 全シードの状態系列をまとめたファイル名（hdphsmm_nmax_multi_resume.py の出力と合わせる）
COMBINED_SEQUENCE_FILENAME = 'hsmm_state_sequence_all.csv'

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
    combined_sequence_file = timestamp_dir / COMBINED_SEQUENCE_FILENAME
    if combined_sequence_file.exists():
        # 新形式: 全シードの状態系列が1ファイルにまとまっている（列 seed_00, seed_01, ...）
        sequence_files = []
    else:
        # 旧形式: シードごとに hsmm_state_sequence_XX_*.csv
        sequence_files = sorted(timestamp_dir.glob('hsmm_state_sequence_[0-9]*.csv'))

    summaries = {}
    sequences = {}

    if combined_sequence_file.exists():
        try:
            df_all = pd.read_csv(combined_sequence_file)
            for col in df_all.columns:
                if col.startswith('seed_'):
                    seed_id = int(col[len('seed_'):])
                    sequences[seed_id] = pd.DataFrame({
                        'time_index': df_all['time_index'],
                        'state': df_all[col],
                    })
        except Exception as e:
            print(f"     ⚠️ 時系列シーケンス読込失敗 ({combined_sequence_file.name}): {e}")
    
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

    以前は「時刻 × シード」の二重ループで1点ずつ iloc 参照していたが、100シードだと
    1項目あたり数十秒かかるため、シード×時刻の行列にまとめて numpy で一括集計する。
    出力（同票時の選び方を含む）は以前の実装と同じになるようにしている：
      - 投票は対応表で写像した状態。対応表にない状態(NaN)は棄権扱い
      - 同票のときは、シードの並び順で先に現れた状態を採用
        （以前の pd.Series(votes).value_counts() の先頭と同じ）
    """
    seed_ids = list(sequences.keys())
    n_seeds = len(seed_ids)

    # 写像後の状態を (シード数 × 時刻) の行列に並べる。系列が短い部分は NaN（棄権）
    mapped = np.full((n_seeds, max_time_index), np.nan)
    for i, seed_id in enumerate(seed_ids):
        states = sequences[seed_id]['state']
        if seed_id in correspondence:
            m = states.map(correspondence[seed_id]).to_numpy(dtype=float, copy=True)
        else:
            m = states.to_numpy(dtype=float, copy=True)
        # 待機状態(0)は固定で待機状態ID(-2)へマップ
        m[states.to_numpy() == 0] = STANDBY_STATE_ID
        n = min(len(m), max_time_index)
        mapped[i, :n] = m[:n]

    valid = ~np.isnan(mapped)
    num_votes = valid.sum(axis=0)

    # 状態ごとの得票数と、最初にその状態へ投票したシードの位置
    candidates = np.unique(mapped[valid])
    best_state = np.full(max_time_index, STANDBY_STATE_ID, dtype=np.int64)
    best_count = np.zeros(max_time_index, dtype=np.int64)
    best_first = np.full(max_time_index, n_seeds, dtype=np.int64)
    for s in candidates:
        hit = mapped == s
        count = hit.sum(axis=0)
        first = np.where(hit.any(axis=0), hit.argmax(axis=0), n_seeds)
        better = (count > best_count) | ((count == best_count) & (count > 0) & (first < best_first))
        best_state[better] = int(s)
        best_count[better] = count[better]
        best_first[better] = first[better]

    confidence = np.where(num_votes > 0, best_count / np.maximum(num_votes, 1), 0.0)

    seed_labels = np.array([str(s) for s in seed_ids], dtype=object)
    seed_votes = [','.join(seed_labels[valid[:, t]]) for t in range(max_time_index)]

    # 確信度が低い（0.5未満）部分を前後の状態で時間平滑化
    # （直前は平滑化後、直後は平滑化前の値を見る逐次処理。以前の実装と同じ）
    smoothed = best_state.copy()
    for t in range(1, max_time_index - 1):
        if confidence[t] < 0.5 and smoothed[t - 1] == smoothed[t + 1]:
            smoothed[t] = smoothed[t - 1]

    return pd.DataFrame({
        'time_index': np.arange(max_time_index),
        'voted_state': best_state,
        'confidence': confidence,
        'num_votes': num_votes,
        'seed_votes': seed_votes,
        'smoothed_state': smoothed,
    })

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

def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="HDP-HSMM結果のDBSCAN状態対応付け・多数決")
    parser.add_argument(
        '--fiscal-years', type=str, default='2021,2022,2023,2025',
        help='カンマ区切りの対象年度（既定: 2021,2022,2023,2025）',
    )
    parser.add_argument(
        '--num-seeds', type=int, default=None,
        help='シード数を増やして計算した結果（result/大林新星和不動産_FY{年度}_seed{N}）を対象にする場合に指定。'
             '未指定時は従来どおり result_大林新星和不動産_FY{年度} を対象にする',
    )
    parser.add_argument(
        '--result-root', type=str, default=None,
        help='hdphsmm_nmax_multi_resume.py に --result-root を指定して計算した場合、同じフォルダを指定する'
             '（その下の 大林新星和不動産_FY{年度}/ を処理する）',
    )
    parser.add_argument(
        '--eps', type=float, default=DBSCAN_EPS,
        help=f'DBSCANの eps（既定: {DBSCAN_EPS}）',
    )
    parser.add_argument(
        '--min-samples', type=int, default=None,
        help=f'DBSCANの min_samples（固定値）。--min-samples-frac と同時には使わない（どちらも未指定時: {DBSCAN_MIN_SAMPLES}）',
    )
    parser.add_argument(
        '--min-samples-frac', type=float, default=None,
        help='min_samples をシード数（読み込めたサマリー数）に対する割合で指定する（例: 0.3 → 100シードなら30）。'
             '「その割合以上のシードで再現された状態をモードとみなす」という意味になる',
    )
    parser.add_argument(
        '--houses', type=str, default=None,
        help='カンマ区切りの対象号地（例: "80,84,124"）。未指定時は全号地',
    )
    parser.add_argument(
        '--output-root', type=str, default=None,
        help='図・CSVの出力先。指定すると {output-root}/FY{年度}/{号地}号地/ に出力し、結果フォルダには書き込まない'
             '（パラメータ確認用）。未指定時は従来どおり各タイムスタンプフォルダに出力する',
    )
    args = parser.parse_args()
    if args.min_samples is not None and args.min_samples_frac is not None:
        parser.error('--min-samples と --min-samples-frac は同時に指定できません')
    return args


def main():
    args = parse_args()
    fy_years = [y.strip() for y in args.fiscal_years.split(',') if y.strip()]
    nmax = 20
    target_houses = {h.strip() for h in args.houses.split(',')} if args.houses else None
    eps = args.eps
    if args.min_samples_frac is not None:
        print(f"DBSCAN: eps={eps}, min_samples=シード数×{args.min_samples_frac}")
    else:
        print(f"DBSCAN: eps={eps}, min_samples={args.min_samples or DBSCAN_MIN_SAMPLES}")

    for fy_year in fy_years:
        if args.result_root:
            base_dir = Path(args.result_root).expanduser().resolve() / f'大林新星和不動産_FY{fy_year}'
        elif args.num_seeds:
            base_dir = Path(f'/home/ioroi/H/HDP-HSMM_trialver/result/大林新星和不動産_FY{fy_year}_seed{args.num_seeds}')
        else:
            base_dir = Path(f'/home/ioroi/H/HDP-HSMM_trialver/result_大林新星和不動産_FY{fy_year}')
        print(f"年度: FY{fy_year}")
    
        if not base_dir.exists():
            print(f"{base_dir}が見つかりません。スキップします。")
            continue
    
        # 🛠️ すべての号地に対して実行
        house_dirs = sorted([d for d in base_dir.iterdir() if d.is_dir() and d.name.endswith('号地')])
        if target_houses:
            house_dirs = [d for d in house_dirs if d.name.replace('号地', '') in target_houses]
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
                    
                    if args.min_samples_frac is not None:
                        min_samples = max(2, int(round(args.min_samples_frac * len(summaries))))
                    else:
                        min_samples = args.min_samples or DBSCAN_MIN_SAMPLES

                    if args.output_root:
                        output_dir = Path(args.output_root).expanduser().resolve() / f'FY{fy_year}' / house_dir.name
                        output_dir.mkdir(parents=True, exist_ok=True)
                    else:
                        output_dir = timestamp_dir

                    # 1. DBSCANクラスタリング & 散布図保存
                    print(f"         📝 DBSCANクラスタリング実行中... (eps={eps}, min_samples={min_samples})")
                    correspondence = run_dbscan_and_plot(
                        house_id=house_id,
                        target_name=target_name,
                        summaries=summaries,
                        output_dir=output_dir,
                        eps=eps,
                        min_samples=min_samples
                    )
                    
                    if not correspondence:
                        print("         ❌ クラスタ対応表の作成に失敗しました。")
                        continue
                        
                    # 2. 多数決投票と時間平滑化
                    print("         📝 多数決投票と平滑化を実行中...")
                    df_voting = run_ensemble_voting(sequences, correspondence)
                    
                    # 3. モード系列CSV保存
                    csv_filename = f"ensemble_states_{house_id}号地_{target_name}_Nmax{nmax}.csv"
                    csv_path = output_dir / csv_filename
                    df_voting.to_csv(csv_path, index=False, encoding='utf-8-sig')
                    print(f"         💾 モード系列CSVを保存しました: {csv_filename}")

                    # 4. ヒートマップ描画・保存
                    plot_and_save_heatmap(df_voting, house_id, target_name, output_dir)

if __name__ == '__main__':
    main()
