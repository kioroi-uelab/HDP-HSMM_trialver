"""
HDP-HSMM with Zero-Value Exclusion - Hyperparameter Tuning
==========================================================

複数のハイパーパラメータセットで HDP-HSMM を実行し、最適な状態分布を探索
- Nmax: 5, 6, 8
- kappa_0: 0.01, 0.03, 0.05
- gamma: 4.0, 6.0, 8.0

ユーザーは統計結果を見て、最良のパラメータセットを選択できます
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
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
import sys

# 乱数シード固定
np.random.seed(42)

house_maker = "大林新星和不動産"
house_number = "80"
target_columns = ['湯消費量（風呂）']

# ================================================================================
# パラメータ設定
# ================================================================================
ZERO_EXCLUSION_THRESHOLD = 0.1
EXCLUDE_ZERO = True

# ハイパーパラメータグリッド
HYPERPARAMETER_GRID = [
    # (Nmax, gamma, alpha, kappa_0, 説明)
    (5, 4.0, 2.0, 0.03, "ベースライン"),
    (6, 4.0, 2.0, 0.03, "Nmax増加（6状態）"),
    (8, 4.0, 2.0, 0.03, "Nmax増加（8状態）"),
    (5, 4.0, 2.0, 0.01, "kappa_0縮小（0.01）"),
    (6, 4.0, 2.0, 0.01, "Nmax=6 + kappa_0=0.01"),
    (8, 4.0, 2.0, 0.01, "Nmax=8 + kappa_0=0.01"),
    (5, 6.0, 2.0, 0.03, "gamma増加（6.0）"),
    (6, 6.0, 2.0, 0.03, "Nmax=6 + gamma=6.0"),
]

# ================================================================================
# ファイル読み込み
# ================================================================================
if len(sys.argv) > 1:
    file_path = sys.argv[1]
else:
    file_path = f"/mnt/d/マイドライブ/01_研究/02_円山町/1_データ前処理/12_一括処理後データ/{house_maker}/{house_number}号地/{house_number}_30Min.csv"

if not Path(file_path).exists():
    print(f"\n⚠️ ファイルが見つかりません: {file_path}")
    choice = input("\nファイルパスを入力してください: ").strip()
    if choice:
        file_path = choice
    else:
        raise FileNotFoundError(f"ファイルパスが指定されていません")

df = pd.read_csv(file_path)
df['日時'] = pd.to_datetime(df['日時'])
mask = (df['日時'] >= '2024-04-01') & (df['日時'] <= '2025-03-31 23:30:00')
df_2024 = df.loc[mask].copy()

data_raw = df_2024[target_columns].fillna(0).values

print(f"\n使用ファイル: {file_path}")
print(f"2024年度データ件数: {len(df_2024)}")
print(f"0値除外機能: {EXCLUDE_ZERO}")

import pyhsmm

# ================================================================================
# 共通関数（元のスクリプトから）
# ================================================================================
def make_preprocessed_data(raw_values, mode, exclude_zero=False, threshold=0.1):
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
    return result, mask_nonzero, zero_ratio


def save_model_plot(model, obs_data, obs_dim, save_path, title=None):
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


def run_single_experiment(Nmax, gamma_val, alpha_val, kappa_0, exclude_zero=True):
    """HDP-HSMM 学習 + 後処理"""
    
    data_scaled, mask_nonzero, zero_ratio = make_preprocessed_data(
        data_raw, "log1p_standard", exclude_zero=exclude_zero, threshold=ZERO_EXCLUSION_THRESHOLD
    )
    obs_dim = data_scaled.shape[1]

    # HDP-HSMM モデル設定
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

    # 学習設定
    num_iters = 50
    num_procs = 4
    early_stop_enabled = True
    early_stop_window = 10
    early_stop_rel_tol = 2.5e-3
    early_stop_patience = 4
    min_iters_before_early_stop = 25

    # 保存先
    results_dir = (
        Path(__file__).resolve().parents[1]
        / "result"
        / house_maker
        / f"{house_number}号地"
        / f"tuning_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        / "log1p_standard"
        / f"Nmax{Nmax}_gamma{gamma_val}_alpha{alpha_val}_kappa{kappa_0}"
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = results_dir / f"hsmm_training_log_{house_number}_{timestamp}.csv"
    plot_path = results_dir / f"hsmm_result_{house_number}_{timestamp}.png"
    curve_path = results_dir / f"hsmm_learning_curve_{house_number}_{timestamp}.png"
    state_summary_path = results_dir / f"hsmm_state_summary_{house_number}_{timestamp}.csv"

    model.add_data(data_scaled)

    log_rows = []
    total_start = time.time()
    stable_count = 0
    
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

        row = {
            "iteration": itr,
            "log_likelihood": loglike,
            "num_active_states": len(active_states),
            "iter_elapsed_sec": iter_elapsed,
            "total_elapsed_sec": total_elapsed,
            "rel_improvement": np.nan,
        }
        log_rows.append(row)

        if early_stop_enabled and len(log_rows) >= early_stop_window + 1:
            prev_loglike = float(log_rows[-(early_stop_window + 1)]["log_likelihood"])
            rel_improvement = abs(loglike - prev_loglike) / max(1.0, abs(loglike))
            log_rows[-1]["rel_improvement"] = rel_improvement

            if rel_improvement < early_stop_rel_tol:
                stable_count += 1
            else:
                stable_count = 0

        if itr % 10 == 0 or itr == 1:
            print(f"  Iter {itr:02d} | loglike={loglike:.2f} | states={len(active_states)}")

        if (
            early_stop_enabled
            and itr >= min_iters_before_early_stop
            and stable_count >= early_stop_patience
        ):
            print(f"  早期終了 @ iter={itr}")
            break

        if itr % 5 == 0 or itr == num_iters:
            log_df = pd.DataFrame(log_rows)
            log_df.to_csv(log_path, index=False, encoding="utf-8-sig")

    if len(log_rows) > 0:
        log_df = pd.DataFrame(log_rows)
        log_df.to_csv(log_path, index=False, encoding="utf-8-sig")

    save_model_plot(model, data_scaled, obs_dim, plot_path, title="HDP-HSMM Result")

    # ================================================================================
    # 後処理：0値を State 0 に割り当て
    # ================================================================================
    if exclude_zero and len(model.states_list) > 0:
        stateseq_nonzero = np.asarray(model.states_list[0].stateseq, dtype=int)
        stateseq_full = np.full(len(data_raw), -1, dtype=int)
        stateseq_full[mask_nonzero] = stateseq_nonzero
        stateseq_full[~mask_nonzero] = 0
    else:
        stateseq_full = np.asarray(model.states_list[0].stateseq, dtype=int) if len(model.states_list) > 0 else np.array([])

    # State別要約
    if len(model.states_list) == 0 or len(stateseq_full) == 0:
        return None

    time_step_minutes = 30.0
    if "日時" in df_2024.columns and len(df_2024) >= 2:
        dt = df_2024["日時"].sort_values().diff().dropna().dt.total_seconds() / 60.0
        if len(dt) > 0 and np.isfinite(dt.median()):
            time_step_minutes = float(dt.median())

    state_data_sums = {}
    state_data_counts = {}
    state_duration_steps = {}
    state_segment_counts = {}

    seq_raw = data_raw
    unique_states = np.unique(stateseq_full)
    
    for st in unique_states:
        if st < 0:
            continue
        st_int = int(st)
        mask = stateseq_full == st_int
        st_values = seq_raw[mask]
        
        if st_values.size == 0:
            continue

        state_data_sums[st_int] = st_values.sum(axis=0)
        state_data_counts[st_int] = st_values.shape[0]

    if len(stateseq_full) > 0:
        run_start_flags = np.r_[True, stateseq_full[1:] != stateseq_full[:-1]]
        run_starts = np.where(run_start_flags)[0]
        run_states = stateseq_full[run_starts]
        run_ends = np.r_[run_starts[1:], len(stateseq_full)]
        run_lengths = run_ends - run_starts

        for st, run_len in zip(run_states, run_lengths):
            if st < 0:
                continue
            st_int = int(st)
            state_duration_steps[st_int] = state_duration_steps.get(st_int, 0) + int(run_len)
            state_segment_counts[st_int] = state_segment_counts.get(st_int, 0) + 1

    summary_rows = []
    for st in sorted(state_data_counts.keys()):
        if st < 0:
            continue
        count = state_data_counts[st]
        seg_count = state_segment_counts.get(st, 0)
        if count == 0 or seg_count == 0:
            continue

        means = state_data_sums[st] / count
        avg_duration_minutes = (state_duration_steps[st] / seg_count) * time_step_minutes

        row = {
            "state": st,
            "n_points": int(count),
            "n_segments": int(seg_count),
            "avg_duration_min": float(avg_duration_minutes),
        }
        for col, val in zip(target_columns, means):
            row[f"mean_{col}"] = float(val)
        summary_rows.append(row)

    if len(summary_rows) > 0:
        state_summary_df = pd.DataFrame(summary_rows).sort_values("state")
        state_summary_df.to_csv(state_summary_path, index=False, encoding="utf-8-sig")
        return state_summary_df
    
    return None


# ================================================================================
# メイン実行
# ================================================================================
print("\n" + "="*80)
print("ハイパーパラメータグリッドサーチを開始します")
print("="*80 + "\n")

results_summary = []

for idx, (Nmax, gamma_val, alpha_val, kappa_0, desc) in enumerate(HYPERPARAMETER_GRID, 1):
    print(f"\n[{idx}/{len(HYPERPARAMETER_GRID)}] {desc}")
    print(f"  Nmax={Nmax}, gamma={gamma_val}, alpha={alpha_val}, kappa_0={kappa_0}")
    print("-" * 80)
    
    try:
        state_summary = run_single_experiment(Nmax, gamma_val, alpha_val, kappa_0, exclude_zero=EXCLUDE_ZERO)
        
        if state_summary is not None:
            n_active_states = len(state_summary[state_summary['state'] != 0])
            consumption_values = state_summary[state_summary['state'] != 0]['mean_湯消費量（風呂）'].values
            
            result_record = {
                'description': desc,
                'Nmax': Nmax,
                'gamma': gamma_val,
                'alpha': alpha_val,
                'kappa_0': kappa_0,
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

# ================================================================================
# 結果の総括
# ================================================================================
print("\n" + "="*80)
print("グリッドサーチ結果の総括")
print("="*80 + "\n")

if len(results_summary) > 0:
    results_df = pd.DataFrame(results_summary)
    print(results_df[['description', 'n_active_states', 'consumption_mean', 'consumption_std', 'consumption_min', 'consumption_max']].to_string(index=False))
    
    # 最良のパラメータセットを特定
    print("\n" + "-"*80)
    print("【推奨パラメータセット】")
    print("-"*80)
    
    # 多様性スコア = std / mean （大きいほど多様）
    results_df['diversity_score'] = results_df['consumption_std'] / results_df['consumption_mean'].clip(lower=0.1)
    best_idx = results_df['diversity_score'].idxmax()
    best_result = results_df.iloc[best_idx]
    
    print(f"最高の多様性: {best_result['description']}")
    print(f"  Nmax={best_result['Nmax']}, gamma={best_result['gamma']}, kappa_0={best_result['kappa_0']}")
    print(f"  多様性スコア: {best_result['diversity_score']:.3f}")
    print(f"  消費量: {best_result['consumption_mean']:.1f}L (±{best_result['consumption_std']:.1f}L)")
else:
    print("⚠️ 結果が生成されませんでした")

print("\n" + "="*80)
print("すべての実行が完了しました")
print("="*80)
