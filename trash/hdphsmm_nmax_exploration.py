"""
Nmax最適化：複数Nmax値での多シード実行による状態安定性検証
================================================================

先生のアドバイスに基づき、複数Nmaxで8シード実行を行い、
出現頻度が高い状態（≥6/8）を「意味のある状態」として判定。
これにより客観的にNmaxを決定する。

実行：python hdphsmm_nmax_exploration.py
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
import json

# 乱数シード固定用
np.random.seed(42)

# ================================================================================
# グローバル設定
# ================================================================================
house_maker = "大林新星和不動産"
target_columns = ['湯消費量（風呂）']
ZERO_EXCLUSION_THRESHOLD = 0.1
EXCLUDE_ZERO = True

# テスト対象のNmax値
NMAX_VALUES = [8, 10, 12, 15, 20]

# 固定パラメータ
FIXED_PARAMS = {
    'gamma': 6.0,
    'alpha': 2.0,
    'kappa_0': 0.03,
}

NUM_SEEDS = 8
TARGET_HOUSES = ['80']  # まずは80号地でテスト

# ================================================================================
# 共通関数群
# ================================================================================
def make_preprocessed_data(raw_values, mode, exclude_zero=False, threshold=0.1):
    """前処理: 0値除外とスケーリング"""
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


def run_single_experiment(seed_num, Nmax, gamma_val, alpha_val, kappa_0, 
                          exclude_zero=True, data_scaled=None, mask_nonzero=None, 
                          df_2024=None, results_dir=None, scaler=None, mean_log1p=None):
    """HDP-HSMM 学習 + 後処理"""
    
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
    early_stop_rel_tol = 2.5e-3
    early_stop_patience = 4
    min_iters_before_early_stop = 25

    model.add_data(data_scaled)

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
    state_segment_counts = {}

    for state in sorted(np.unique(stateseq)):
        state_data_sums[state] = 0.0
        state_duration_steps[state] = 0
        state_counts[state] = 0
        state_segment_counts[state] = 0

    for t in range(len(data_scaled)):
        state = stateseq[t]
        state_counts[state] += 1
        state_data_sums[state] += data_scaled[t, 0]

    if exclude_zero:
        run_start_flags = np.r_[True, stateseq_full[1:] != stateseq_full[:-1]]
        run_starts = np.where(run_start_flags)[0]
        
        if len(run_starts) > 0:
            for i, start_idx in enumerate(run_starts):
                end_idx = run_starts[i + 1] if i + 1 < len(run_starts) else len(stateseq_full)
                state = stateseq_full[start_idx]
                duration = end_idx - start_idx
                state_duration_steps[state] += duration
                state_segment_counts[state] += 1

    time_step_minutes = 30
    
    for st in sorted(state_counts.keys()):
        count = state_counts[st]
        if count == 0:
            continue
        
        seg_count = state_segment_counts.get(st, 0)
        if seg_count == 0:
            continue
        
        means_scaled = state_data_sums[st] / count
        avg_duration_minutes = (state_duration_steps[st] / seg_count) * time_step_minutes

        if exclude_zero and st == 0:
            means_original = 0.0
        elif scaler is not None and mean_log1p is not None:
            means_log1p = means_scaled * scaler.scale_[0] + scaler.mean_[0]
            means_original = np.exp(means_log1p) - 1
        else:
            means_original = means_scaled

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
        return state_summary_df
    
    return None


# ================================================================================
# メイン処理：複数Nmaxの探索
# ================================================================================
print("="*80)
print("HDP-HSMM: Nmax最適化による状態安定性検証")
print("="*80)
print(f"テスト対象Nmax: {NMAX_VALUES}")
print(f"各Nmaxでシード数: {NUM_SEEDS}")
print(f"固定パラメータ: γ={FIXED_PARAMS['gamma']}, α={FIXED_PARAMS['alpha']}, κ₀={FIXED_PARAMS['kappa_0']}")
print("="*80 + "\n")

# 全結果を保存する辞書
all_results = {}  # {Nmax: {seed: state_summary_df}}

for house_number in TARGET_HOUSES:
    print(f"\n【{house_number}号地の分析開始】\n")
    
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
    
    print(f"ファイル: {file_path}")
    print(f"2024年度データ件数: {len(df_2024)}\n")
    
    # 前処理（1回のみ）
    data_scaled, mask_nonzero, zero_ratio, scaler, mean_log1p = make_preprocessed_data(
        data_raw, "log1p_standard", exclude_zero=EXCLUDE_ZERO, threshold=ZERO_EXCLUSION_THRESHOLD
    )
    
    print(f"ゼロ値比率: {zero_ratio:.1%}")
    print(f"訓練データサイズ: {np.sum(mask_nonzero)}\n")
    
    # ===============================
    # 各Nmaxでの実行
    # ===============================
    for nmax in NMAX_VALUES:
        print(f"\n{'='*80}")
        print(f"【Nmax={nmax}での実行開始】")
        print(f"{'='*80}\n")
        
        # 結果保存ディレクトリ作成
        timestamp_main = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_dir = (
            Path(__file__).resolve().parents[1]
            / "result"
            / house_maker
            / f"{house_number}号地"
            / "nmax_exploration"
            / f"Nmax{nmax}_gamma{FIXED_PARAMS['gamma']}_alpha{FIXED_PARAMS['alpha']}_kappa{FIXED_PARAMS['kappa_0']}"
            / timestamp_main
        )
        results_dir.mkdir(parents=True, exist_ok=True)
        
        all_results[nmax] = {}
        results_summary = []
        
        # 8シード実行
        for seed in range(NUM_SEEDS):
            print(f"[Seed {seed:02d}/{NUM_SEEDS-1:02d}]", end=" ")
            
            try:
                state_summary = run_single_experiment(
                    seed,
                    nmax,
                    FIXED_PARAMS['gamma'],
                    FIXED_PARAMS['alpha'],
                    FIXED_PARAMS['kappa_0'],
                    exclude_zero=EXCLUDE_ZERO,
                    data_scaled=data_scaled,
                    mask_nonzero=mask_nonzero,
                    df_2024=df_2024,
                    results_dir=results_dir,
                    scaler=scaler,
                    mean_log1p=mean_log1p
                )
                
                if state_summary is not None:
                    all_results[nmax][seed] = state_summary
                    n_active_states = len(state_summary[state_summary['state'] != 0])
                    print(f"✓ 活動状態数: {n_active_states}")
                    
                    result_record = {
                        'seed': seed,
                        'nmax': nmax,
                        'n_active_states': n_active_states,
                    }
                    results_summary.append(result_record)
                else:
                    print(f"⚠️ 結果が生成されませんでした")
            
            except Exception as e:
                print(f"❌ エラー: {e}")
        
        # Nmax完了メッセージ
        if results_summary:
            summary_df = pd.DataFrame(results_summary)
            mean_states = summary_df['n_active_states'].mean()
            std_states = summary_df['n_active_states'].std()
            print(f"\n✅ Nmax={nmax}完了")
            print(f"   活動状態数 (平均±標準偏差): {mean_states:.1f}±{std_states:.1f}")
            
            # 結果サマリーをCSV保存
            summary_path = results_dir / f"summary_nmax{nmax}.csv"
            summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

print(f"\n\n{'='*80}")
print("✅ すべてのNmaxでの実行が完了しました")
print(f"{'='*80}\n")

# ===============================
# 状態安定性分析用に結果を保存
# ===============================
analysis_output_dir = (
    Path(__file__).resolve().parents[1]
    / "result"
    / house_maker
    / f"{TARGET_HOUSES[0]}号地"
    / "nmax_exploration"
    / "analysis"
)
analysis_output_dir.mkdir(parents=True, exist_ok=True)

# Pickle形式で保存
import pickle
results_path = analysis_output_dir / "all_results.pkl"
with open(results_path, 'wb') as f:
    pickle.dump(all_results, f)

print(f"📊 詳細結果を保存: {results_path}")
print(f"\n次のステップ:")
print(f"  1. Jupyter Notebookで 'nmax_stability_analysis.ipynb' を実行")
print(f"  2. 状態出現頻度の分析グラフを確認")
print(f"  3. 最適Nmaxを決定")
