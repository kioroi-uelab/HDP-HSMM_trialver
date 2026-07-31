"""
HDP-HSMM with Zero-Value Exclusion - Multi-House Implementation
================================================================

複数住宅を効率的に処理
- Nmax=6, gamma=6.0, alpha=2.0, kappa_0=0.03（最適パラメータ）
- 8シード実行して安定性を検証
- 複数住宅をループで処理
"""

import pandas as pd
import numpy as np
import time
from datetime import datetime
from pathlib import Path
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import pyhsmm

# 乱数シード固定用
np.random.seed(42)

# ================================================================================
# グローバル設定
# ================================================================================
house_maker = "大林新星和不動産"
target_columns = ['湯消費量（風呂）']
ZERO_EXCLUSION_THRESHOLD = 0.1
EXCLUDE_ZERO = True

OPTIMAL_PARAMS = {
    'Nmax': 6,
    'gamma': 6.0,
    'alpha': 2.0,
    'kappa_0': 0.03,
}

NUM_SEEDS = 8
TARGET_HOUSES = ['80', '94', '120']  # 処理対象住宅

# ================================================================================
# 共通関数群
# ================================================================================
def make_preprocessed_data(raw_values, mode, exclude_zero=False, threshold=0.1):
    """前処理: 0値除外とスケーリング
    
    Returns:
        result: 標準化後のデータ
        mask_nonzero: 0値以外のマスク
        zero_ratio: 0値の比率
        scaler: StandardScaler オブジェクト（逆変換用）
        mean_log1p: log1p変換後のデータ平均（逆変換用）
    """
    mask_nonzero = raw_values[:, 0] > threshold
    zero_ratio = np.sum(~mask_nonzero) / len(raw_values)
    
    if exclude_zero:
        if np.sum(mask_nonzero) == 0:
            raise ValueError("警告: すべてのデータが0です。")
        raw_nonzero = raw_values[mask_nonzero]
    else:
        raw_nonzero = raw_values

    nonnegative_values = np.clip(raw_nonzero, a_min=0.0, a_max=None)

    if mode == "log1p_standard":
        transformed = np.log1p(nonnegative_values)
        scaler = StandardScaler()
    else:
        raise ValueError(f"Unknown preprocess mode: {mode}")

    result = scaler.fit_transform(transformed)
    mean_log1p = float(np.mean(transformed))
    
    return result, mask_nonzero, zero_ratio, scaler, mean_log1p


def save_model_plot(model, obs_data, obs_dim, save_path, title=None):
    """モデル結果をプロット"""
    if obs_dim >= 2 or len(model.states_list) == 0:
        return

    stateseq = np.asarray(model.states_list[0].stateseq, dtype=int)
    time_index = np.arange(len(obs_data))
    cmap = plt.get_cmap("tab20")
    unique_states = np.unique(stateseq)
    state_colors = {state: cmap(int(state) % cmap.N) for state in unique_states}

    fig, (ax_obs, ax_state) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                                            gridspec_kw={"height_ratios": [3, 1]})

    ax_obs.plot(time_index, obs_data[:, 0], color="0.75", linewidth=1.0, label="observation")
    ax_obs.scatter(
        time_index,
        obs_data[:, 0],
        c=[state_colors[s] for s in stateseq],
        s=8,
        linewidths=0,
    )

    for state in unique_states:
        mask = stateseq == state
        if not np.any(mask):
            continue
        ax_obs.axhline(
            float(np.mean(obs_data[mask, 0])),
            color=state_colors[state],
            linestyle="--",
            linewidth=1.0,
            alpha=0.9,
        )

    ax_obs.set_ylabel("observation")
    ax_obs.set_title(title or "HDP-HSMM Result")
    ax_obs.grid(alpha=0.25)

    ax_state.step(time_index, stateseq, where="post", color="black", linewidth=1.0)
    ax_state.set_xlabel("Time index")
    ax_state.set_ylabel("state")
    ax_state.set_yticks(sorted(unique_states.tolist()))
    ax_state.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_single_experiment(seed_num, Nmax, gamma_val, alpha_val, kappa_0, 
                          exclude_zero=True, data_scaled=None, mask_nonzero=None, 
                          df_2024=None, results_dir=None, scaler=None, mean_log1p=None):
    """HDP-HSMM 学習 + 後処理
    
    Args:
        scaler: 逆変換用の StandardScaler
        mean_log1p: 逆変換用の log1p データ平均
    """
    
    np.random.seed(seed_num * 1000 + 42)
    
    obs_dim = data_scaled.shape[1]

    obs_distns = [pyhsmm.distributions.Gaussian(
        mu_0=np.zeros(obs_dim), sigma_0=np.eye(obs_dim), kappa_0=kappa_0, nu_0=obs_dim+2
    ) for _ in range(Nmax)]

    dur_distns = [pyhsmm.distributions.PoissonDuration(
        alpha_0=10, beta_0=2
    ) for _ in range(Nmax)]

    model = pyhsmm.models.WeakLimitHDPHSMM(
        alpha=alpha_val,
        gamma=gamma_val,
        obs_distns=obs_distns,
        dur_distns=dur_distns
    )

    num_iters = 50
    num_procs = 4
    early_stop_enabled = True
    early_stop_window = 10
    early_stop_rel_tol = 2.5e-3
    early_stop_patience = 4
    min_iters_before_early_stop = 25

    model.add_data(data_scaled)

    log_rows = []
    total_start = time.time()
    stable_count = 0
    prev_loglike = None
    
    for itr in range(1, num_iters + 1):
        iter_start = time.time()
        effective_num_procs = min(num_procs, len(model.states_list))
        model.resample_model(num_procs=effective_num_procs)

        loglike = float(model.log_likelihood())
        active_states = set()
        for s in model.states_list:
            active_states.update(np.unique(s.stateseq).tolist())

        iter_elapsed = time.time() - iter_start
        total_elapsed = time.time() - total_start

        log_rows.append({
            'iteration': itr,
            'loglike': loglike,
            'active_states': len(active_states),
            'elapsed': iter_elapsed,
        })

        if itr % 10 == 1 or itr == num_iters:
            print(f"  Seed {seed_num:02d} Iter {itr:02d} | loglike={loglike:.2f} | states={len(active_states)}")

        if early_stop_enabled and itr >= min_iters_before_early_stop:
            if prev_loglike is not None:
                rel_change = abs(loglike - prev_loglike) / (abs(prev_loglike) + 1e-10)
                if rel_change < early_stop_rel_tol:
                    stable_count += 1
                    if stable_count >= early_stop_patience:
                        print(f"  Seed {seed_num:02d} 早期終了 @ iter={itr}")
                        break
                else:
                    stable_count = 0
            prev_loglike = loglike

    stateseq = np.asarray(model.states_list[0].stateseq, dtype=int)
    
    if exclude_zero:
        stateseq_full = np.zeros(len(mask_nonzero), dtype=int)
        stateseq_full[mask_nonzero] = stateseq
    else:
        stateseq_full = stateseq

    state_summary_rows = []
    state_data_sums = {}
    state_duration_steps = {}
    state_counts = {}
    state_segment_counts = {}  # 追加: 状態ごとのセグメント数を計数

    for state in sorted(np.unique(stateseq)):
        state_data_sums[state] = 0.0
        state_duration_steps[state] = 0
        state_counts[state] = 0
        state_segment_counts[state] = 0  # 初期化

    for t in range(len(data_scaled)):
        state = stateseq[t]
        state_counts[state] += 1
        state_data_sums[state] += data_scaled[t, 0]

    if exclude_zero:
        # 重要: セグメント計数は 復元後の全時系列(stateseq_full) 上で行う
        # これにより、実際のデータ上での正しい継続時間パターンを捉える
        run_start_flags = np.r_[True, stateseq_full[1:] != stateseq_full[:-1]]
        run_starts = np.where(run_start_flags)[0]
        
        if len(run_starts) > 0:
            for i, start_idx in enumerate(run_starts):
                end_idx = run_starts[i + 1] if i + 1 < len(run_starts) else len(stateseq_full)
                state = stateseq_full[start_idx]
                duration = end_idx - start_idx
                state_duration_steps[state] += duration
                state_segment_counts[state] += 1  # 状態ごとのセグメント数をカウント（全時系列上）

    time_step_minutes = 30
    
    for st in sorted(state_counts.keys()):
        count = state_counts[st]
        if count == 0:
            continue
        
        # セグメント数が復元データ上で0の場合もスキップ（念のため）
        seg_count = state_segment_counts.get(st, 0)
        if seg_count == 0:
            continue
        
        means_scaled = state_data_sums[st] / count  # 標準化スケール上の値
        avg_duration_minutes = (state_duration_steps[st] / seg_count) * time_step_minutes

        # 逆変換: 標準化スケール -> log1p -> 元の値
        # 重要: State 0 は復元データ上で0値位置に割り当てられているため、平均消費量は必ず0
        if exclude_zero and st == 0:
            means_original = 0.0
        elif scaler is not None and mean_log1p is not None:
            means_log1p = means_scaled * scaler.scale_[0] + scaler.mean_[0]
            means_original = np.exp(means_log1p) - 1
        else:
            means_original = means_scaled  # フォールバック

        row = {
            "state": st,
            "n_points": int(count),
            "n_segments": int(seg_count),
            "avg_duration_min": float(avg_duration_minutes),
        }
        for col, val in zip(target_columns, [means_original]):
            row[f"mean_{col}"] = float(val)
        state_summary_rows.append(row)

    if len(state_summary_rows) > 0:
        state_summary_df = pd.DataFrame(state_summary_rows).sort_values("state")
        state_summary_path = results_dir / f"hsmm_state_summary_{seed_num:02d}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        state_summary_df.to_csv(state_summary_path, index=False, encoding="utf-8-sig")
        
        # State sequence も保存（日時情報付き）
        datetime_col = df_2024['日時'].values[:len(stateseq_full)]
        datetime_series = pd.Series(pd.to_datetime(datetime_col))
        
        state_seq_df = pd.DataFrame({
            'datetime': datetime_col,
            'date': datetime_series.dt.date,
            'time': datetime_series.dt.strftime('%H:%M'),
            'hour': datetime_series.dt.hour,
            'minute': datetime_series.dt.minute,
            'day_of_week': datetime_series.dt.day_name(),
            'time_index': np.arange(len(stateseq_full)),
            'state': stateseq_full,
        })
        state_seq_path = results_dir / f"hsmm_state_sequence_{seed_num:02d}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        state_seq_df.to_csv(state_seq_path, index=False, encoding="utf-8-sig")
        
        return state_summary_df
    
    return None


# ================================================================================
# メイン処理：複数住宅をループで処理
# ================================================================================
for house_number in TARGET_HOUSES:
    print(f"\n{'='*80}")
    print(f"処理開始: {house_number}号地")
    print(f"{'='*80}\n")
    
    # ファイルロード
    file_path = f"/mnt/d/マイドライブ/01_研究/02_円山町/1_データ前処理/12_一括処理後データ/{house_maker}/{house_number}号地/{house_number}_30Min.csv"
    
    if not Path(file_path).exists():
        print(f"⚠️ ファイルが見つかりません: {file_path}\n")
        continue
    
    df = pd.read_csv(file_path)
    df['日時'] = pd.to_datetime(df['日時'])
    mask = (df['日時'] >= '2024-04-01') & (df['日時'] <= '2025-03-31 23:30:00')
    df_2024 = df.loc[mask].copy()
    
    data_raw = df_2024[target_columns].fillna(0).values
    
    print(f"使用ファイル: {file_path}")
    print(f"2024年度データ件数: {len(df_2024)}")
    print(f"0値除外機能: {EXCLUDE_ZERO}\n")
    
    # 前処理
    data_scaled, mask_nonzero, zero_ratio, scaler, mean_log1p = make_preprocessed_data(
        data_raw, "log1p_standard", exclude_zero=EXCLUDE_ZERO, threshold=ZERO_EXCLUSION_THRESHOLD
    )
    
    # 結果保存ディレクトリ作成
    timestamp_main = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = (
        Path(__file__).resolve().parents[1]
        / "result"
        / house_maker
        / f"{house_number}号地"
        / f"optimized_{timestamp_main}"
        / "log1p_standard"
        / f"Nmax{OPTIMAL_PARAMS['Nmax']}_gamma{OPTIMAL_PARAMS['gamma']}_alpha{OPTIMAL_PARAMS['alpha']}_kappa{OPTIMAL_PARAMS['kappa_0']}"
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"【最適化パラメータで複数シード実行】")
    print(f"Nmax={OPTIMAL_PARAMS['Nmax']}, gamma={OPTIMAL_PARAMS['gamma']}, "
          f"alpha={OPTIMAL_PARAMS['alpha']}, kappa_0={OPTIMAL_PARAMS['kappa_0']}")
    print(f"シード数: {NUM_SEEDS}\n")

    results_summary = []

    for seed in range(NUM_SEEDS):
        print(f"[Seed {seed:02d}/{NUM_SEEDS-1:02d}]")
        print("-" * 80)
        
        try:
            state_summary = run_single_experiment(
                seed,
                OPTIMAL_PARAMS['Nmax'],
                OPTIMAL_PARAMS['gamma'],
                OPTIMAL_PARAMS['alpha'],
                OPTIMAL_PARAMS['kappa_0'],
                exclude_zero=EXCLUDE_ZERO,
                data_scaled=data_scaled,
                mask_nonzero=mask_nonzero,
                df_2024=df_2024,
                results_dir=results_dir,
                scaler=scaler,
                mean_log1p=mean_log1p
            )
            
            if state_summary is not None:
                n_active_states = len(state_summary[state_summary['state'] != 0])
                consumption_values = state_summary[state_summary['state'] != 0]['mean_湯消費量（風呂）'].values
                
                result_record = {
                    'seed': seed,
                    'n_active_states': n_active_states,
                    'consumption_mean': consumption_values.mean() if len(consumption_values) > 0 else 0,
                    'consumption_std': consumption_values.std() if len(consumption_values) > 0 else 0,
                    'consumption_min': consumption_values.min() if len(consumption_values) > 0 else 0,
                    'consumption_max': consumption_values.max() if len(consumption_values) > 0 else 0,
                }
                results_summary.append(result_record)
                
                print(f"✓ 完了: {n_active_states}個の稼働状態を発見")
                print(f"  消費量: {consumption_values.mean():.1f}L (±{consumption_values.std():.1f}L)")
                print(f"  範囲: {consumption_values.min():.1f}～{consumption_values.max():.1f}L")
            else:
                print(f"⚠️ 結果が生成されませんでした")
        except Exception as e:
            print(f"❌ エラー: {e}")

    # 結果の総括
    print("\n" + "="*80)
    print(f"【8シード実行結果の総括】")
    print("="*80 + "\n")

    if len(results_summary) > 0:
        results_df = pd.DataFrame(results_summary)
        
        print(results_df[['seed', 'n_active_states', 'consumption_mean', 'consumption_std', 'consumption_min', 'consumption_max']].to_string(index=False))
        
        print(f"\n【統計値】")
        print(f"  稼働状態数: 平均={results_df['n_active_states'].mean():.1f}, "
              f"標準偏差={results_df['n_active_states'].std():.2f}, "
              f"範囲={results_df['n_active_states'].min()}-{results_df['n_active_states'].max()}")
        print(f"  消費量平均: 平均={results_df['consumption_mean'].mean():.1f}L, "
              f"標準偏差={results_df['consumption_mean'].std():.1f}L")
        print(f"  多様性: 平均={(results_df['consumption_std'] / results_df['consumption_mean']).mean():.2f}")
    else:
        print("⚠️ 結果が生成されませんでした")

    print("\n" + "="*80)
    print(f"{house_number}号地の実行が完了しました")
    print("="*80)

print("\n" + "="*80)
print("すべての住宅の処理が完了しました")
print("="*80)
