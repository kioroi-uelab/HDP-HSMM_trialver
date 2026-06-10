"""
HDP-HSMM with Zero-Value Exclusion Preprocessing
=================================================
GMM-HMM の 0値除外パターンを HDP-HSMM に適用した改造版

パイプライン：
  1. 生データから0値を分離（mask_zero）
  2. 非0データのみで HDP-HSMM 学習
  3. 学習終了後、0値レコードを「待機状態」として再割り当て
  4. 元の時系列順序で結果を復元

ユーザーフローのポイント：
  - exclude_zero=True で 0値を除外してクラスタリング
  - 0値割合を自動算出して「mode0（非稼働）」の混合率に反映
  - State結果テーブルと state_sequence 全て、0値を含めて再構成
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

# 乱数シード固定（再現性確保）
np.random.seed(42)

house_maker = "大林新星和不動産"
house_number = "80"
target_columns = [
    '湯消費量（風呂）' 
]

# ================================================================================
# パラメータ設定
# ================================================================================
ZERO_EXCLUSION_THRESHOLD = 0.1  # 0値と判定する閾値（リットル）
EXCLUDE_ZERO = True              # 0値除外機能の ON/OFF
EXPERIMENT_FOLDER_NAME = f"exclude_zero_{datetime.now().strftime('%Y%m%d_%H%M%S')}"  # 実験専用フォルダ名

# ================================================================================
# ファイル読み込み
# ================================================================================
if len(sys.argv) > 1:
    file_path = sys.argv[1]
    print(f"ファイルパス（引数）: {file_path}")
else:
    file_path = f"/mnt/d/マイドライブ/01_研究/02_円山町/1_データ前処理/12_一括処理後データ/{house_maker}/{house_number}号地/{house_number}_30Min.csv"
    print(f"ファイルパス（デフォルト）: {file_path}")

if not Path(file_path).exists():
    print(f"\n⚠️ ファイルが見つかりません: {file_path}")
    choice = input("\nファイルパスを入力してください: ").strip()
    if choice:
        file_path = choice
        if '\\' in file_path:
            import subprocess
            try:
                result = subprocess.run(['wslpath', '-u', file_path], capture_output=True, text=True)
                if result.returncode == 0:
                    file_path = result.stdout.strip()
                    print(f"パス変換完了: {file_path}")
            except Exception as e:
                print(f"パス変換に失敗しました（そのまま試します）: {e}")
    else:
        raise FileNotFoundError(f"ファイルパスが指定されていません")

print(f"使用するファイル: {file_path}\n")
    
df = pd.read_csv(file_path)

# 2024年度（2024-04-01 〜 2025-03-31）の抽出
df['日時'] = pd.to_datetime(df['日時'])
mask = (df['日時'] >= '2024-04-01') & (df['日時'] <= '2025-03-31 23:30:00')
df_2024 = df.loc[mask].copy()

# 指定したカラムを抜き出す
data_raw = df_2024[target_columns].fillna(0).values

print(f"2024年度データ件数: {len(df_2024)}")
print(f"解析対象のカラム数: {data_raw.shape[1]}")
print(f"0値除外機能: {EXCLUDE_ZERO}")
if EXCLUDE_ZERO:
    n_zero = np.sum(data_raw[:, 0] <= ZERO_EXCLUSION_THRESHOLD)
    zero_ratio = n_zero / len(data_raw)
    print(f"0値（<{ZERO_EXCLUSION_THRESHOLD}）の割合: {zero_ratio*100:.1f}% ({n_zero}/{len(data_raw)})")

import pyhsmm

# ================================================================================
# HDP-HSMM モデル設定
# ================================================================================
Nmax = 5  # 待機（短/長）、お湯張り、足し湯、ノイズ

def save_model_plot(model, obs_data, obs_dim, save_path, title=None):
    if obs_dim >= 2:
        model.plot()
        if title is not None:
            plt.suptitle(title)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        return

    if len(model.states_list) == 0:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(np.arange(len(obs_data)), obs_data[:, 0], color="0.3", linewidth=1.2)
        ax.set_xlabel("Time index")
        ax.set_ylabel(target_columns[0])
        ax.set_title(title or "HDP-HSMM Result")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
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


def make_preprocessed_data(raw_values, mode, exclude_zero=False, threshold=0.1):
    """
    前処理 + 0値除外オプション
    
    Args:
        raw_values: (N, D) numpy array
        mode: 前処理モード
        exclude_zero: 0値を除外するか
        threshold: 0値判定の閾値
    
    Returns:
        transformed_data: 前処理済みデータ（非0のみ）
        mask_nonzero: 非0インデックスのマスク
        zero_ratio: 0値の割合
    """
    
    # 0値マスク作成
    mask_nonzero = raw_values[:, 0] > threshold
    zero_ratio = np.sum(~mask_nonzero) / len(raw_values)
    
    if exclude_zero:
        if np.sum(mask_nonzero) == 0:
            raise ValueError("警告: すべてのデータが0です。クラスタリングを中止します。")
        raw_nonzero = raw_values[mask_nonzero]
        print(f"0値除外: {len(raw_values)} → {np.sum(mask_nonzero)} データ (0値割合: {zero_ratio:.1%})")
    else:
        raw_nonzero = raw_values
        print(f"0値を含めて処理します (0値割合: {zero_ratio:.1%})")
    
    # 負値クリッピング
    nonnegative_values = np.clip(raw_nonzero, a_min=0.0, a_max=None)

    if mode == "standard":
        transformed = nonnegative_values
        scaler = StandardScaler()
    elif mode == "robust":
        transformed = nonnegative_values
        scaler = RobustScaler()
    elif mode == "log1p_standard":
        transformed = np.log1p(nonnegative_values)
        scaler = StandardScaler()
    elif mode == "boxcox_standard":
        transformed = np.where(nonnegative_values <= 0.0, 1e-6, nonnegative_values)
        transformed = PowerTransformer(method="box-cox", standardize=False).fit_transform(transformed)
        scaler = StandardScaler()
    elif mode in {"yeojohnson_standard", "yeo_johnson_standard", "yeo-jonson"}:
        transformed = PowerTransformer(method="yeo-johnson", standardize=False).fit_transform(nonnegative_values)
        scaler = StandardScaler()
    elif mode == "log1p":
        return np.log1p(nonnegative_values), mask_nonzero, zero_ratio
    elif mode == "boxcox":
        transformed = np.where(nonnegative_values <= 0.0, 1e-6, nonnegative_values)
        return PowerTransformer(method="box-cox", standardize=False).fit_transform(transformed), mask_nonzero, zero_ratio
    elif mode in {"yeojohnson", "yeo_johnson", "yeo-jonson_noscale"}:
        return PowerTransformer(method="yeo-johnson", standardize=False).fit_transform(nonnegative_values), mask_nonzero, zero_ratio
    else:
        raise ValueError(f"Unknown preprocess mode: {mode}")

    result = scaler.fit_transform(transformed)
    return result, mask_nonzero, zero_ratio


def run_single_experiment(preprocess_mode, gamma_val=6.0, alpha_val=3.0, kappa_0=0.05, exclude_zero=True):
    """
    HDP-HSMM 学習 + 0値除外後処理
    """
    print("=" * 72)
    print(f"前処理モード: {preprocess_mode} (0値除外={exclude_zero})")
    print(f"パラメータ: gamma={gamma_val}, alpha={alpha_val}, kappa_0={kappa_0}")

    # 前処理 + 0値除外
    data_scaled, mask_nonzero, zero_ratio = make_preprocessed_data(
        data_raw, preprocess_mode, exclude_zero=exclude_zero, threshold=ZERO_EXCLUSION_THRESHOLD
    )
    obs_dim = data_scaled.shape[1]
    print(f"前処理後の次元数: {obs_dim}")

    # --- HDP-HSMM モデル設定 ---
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

    # --- 学習設定 ---
    num_iters = 50
    num_procs = 4
    early_stop_enabled = True
    early_stop_window = 10
    early_stop_rel_tol = 2.5e-3
    early_stop_patience = 4
    min_iters_before_early_stop = 25

    # --- 保存先 ---
    suffix = "_exclude_zero" if exclude_zero else ""
    results_dir = (
        Path(__file__).resolve().parents[1]
        / "result"
        / house_maker
        / f"{house_number}号地"
        / EXPERIMENT_FOLDER_NAME
        / preprocess_mode
        / f"gamma{gamma_val}_alpha{alpha_val}_kappa{kappa_0}"
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = results_dir / f"hsmm_training_log_{house_number}_{timestamp}.csv"
    plot_path = results_dir / f"hsmm_result_{house_number}_{timestamp}.png"
    curve_path = results_dir / f"hsmm_learning_curve_{house_number}_{timestamp}.png"
    state_summary_path = results_dir / f"hsmm_state_summary_{house_number}_{timestamp}.csv"

    model.add_data(data_scaled)
    print(f"学習を開始します（iters={num_iters}, 並列数={num_procs}）")

    log_rows = []
    total_start = time.time()
    stable_count = 0
    try:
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

            print(
                f"Iter {itr:03d}/{num_iters} | "
                f"loglike={loglike:.2f} | "
                f"active_states={len(active_states)} | "
                f"iter={iter_elapsed:.2f}s"
            )

            if early_stop_enabled and not np.isnan(log_rows[-1]["rel_improvement"]):
                print(
                    f"  rel_improvement({early_stop_window})={log_rows[-1]['rel_improvement']:.6f} "
                    f"| stable_count={stable_count}/{early_stop_patience}"
                )

            if (
                early_stop_enabled
                and itr >= min_iters_before_early_stop
                and stable_count >= early_stop_patience
            ):
                print(f"早期終了: iter={itr}")
                break

            # 定期保存
            if itr == 1 or itr % 5 == 0 or itr == num_iters:
                log_df = pd.DataFrame(log_rows)
                log_df.to_csv(log_path, index=False, encoding="utf-8-sig")

                plt.figure(figsize=(8, 4.5))
                plt.plot(
                    log_df["iteration"],
                    log_df["log_likelihood"],
                    linewidth=1.8,
                    marker="o",
                    markersize=5,
                )
                plt.xlabel("Iteration")
                plt.ylabel("Log Likelihood")
                plt.title("HDP-HSMM Learning Curve")
                plt.grid(alpha=0.3)
                plt.tight_layout()
                plt.savefig(curve_path, dpi=150, bbox_inches="tight")
                plt.close()
                print(f"途中ログを保存しました: iter={itr}")
    except KeyboardInterrupt:
        print("学習が中断されました。")

    if len(log_rows) > 0:
        log_df = pd.DataFrame(log_rows)
        log_df.to_csv(log_path, index=False, encoding="utf-8-sig")
        print(f"学習ログを保存しました: {log_path}")

    save_model_plot(model, data_scaled, obs_dim, plot_path, title="HDP-HSMM Result")
    print(f"推定結果の図を保存しました: {plot_path}")

    # ================================================================================
    # 【重要】0値除外時の後処理：0値状態を追加して結果を再構成
    # ================================================================================
    if exclude_zero and len(model.states_list) > 0:
        print("\n" + "="*72)
        print("【後処理】0値状態の追加と結果の再構成")
        print("="*72)
        
        # 非0データから得られた state sequence
        stateseq_nonzero = np.asarray(model.states_list[0].stateseq, dtype=int)
        
        # 全データ長分の state sequence を作成（0値は state -1 で初期化）
        stateseq_full = np.full(len(data_raw), -1, dtype=int)
        # 非0インデックスに学習結果を配置
        stateseq_full[mask_nonzero] = stateseq_nonzero
        # 0値インデックスを state 0 に割り当て（待機状態）
        stateseq_full[~mask_nonzero] = 0
        
        print(f"State sequence 再構成: 元の長さ={len(stateseq_full)}")
        print(f"  - 非0データの state: {np.unique(stateseq_nonzero)}")
        print(f"  - 0値レコード数: {np.sum(~mask_nonzero)}")
        print(f"  - 再構成後 State 0（待機）: {np.sum(stateseq_full == 0)}")
    else:
        stateseq_full = np.asarray(model.states_list[0].stateseq, dtype=int) if len(model.states_list) > 0 else np.array([])

    # --- State別要約表の作成 ---
    if len(model.states_list) == 0 or len(stateseq_full) == 0:
        print("State要約の作成をスキップしました。")
    else:
        # 時刻刻み
        time_step_minutes = 30.0
        if "日時" in df_2024.columns and len(df_2024) >= 2:
            dt = df_2024["日時"].sort_values().diff().dropna().dt.total_seconds() / 60.0
            if len(dt) > 0 and np.isfinite(dt.median()):
                time_step_minutes = float(dt.median())

        state_data_sums = {}
        state_data_counts = {}
        state_duration_steps = {}
        state_segment_counts = {}

        # 元データ（0値を含む）で統計を計算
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
            print(f"State要約表を保存しました: {state_summary_path}")
            print("State要約（先頭5行）:")
            print(state_summary_df.head(5).to_string(index=False))

    # --- State sequence を CSV に保存 ---
    try:
        # 日時情報の詳細カラムを作成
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
        state_seq_path = results_dir / f"hsmm_state_sequence_{house_number}_{timestamp}.csv"
        state_seq_df.to_csv(state_seq_path, index=False, encoding="utf-8-sig")
        print(f"State sequence を保存しました: {state_seq_path}")
        print(f"  カラム: datetime, date, time, hour, minute, day_of_week, time_index, state")
        print(f"  先頭5行:")
        print(state_seq_df.head(5).to_string(index=False))
    except Exception as e:
        print(f"State sequence 保存でエラー: {e}")

    # --- モデルを pickle で保存 ---
    try:
        model_path = results_dir / f"hsmm_model_{house_number}_{timestamp}.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"モデルを保存しました: {model_path}")
    except Exception as e:
        print(f"モデル保存でエラー: {e}")


# ================================================================================
# メイン実行
# ================================================================================
preprocess_modes = ["log1p_standard"]
kappa_0_sets = [0.03]

comparison_dir = (
    Path(__file__).resolve().parents[1]
    / "result"
    / house_maker
    / f"{house_number}号地"
)
comparison_dir.mkdir(parents=True, exist_ok=True)

# 複数シードでの安定性確認
seeds = [42, 123, 456, 789, 999, 2024, 2025, 2026]
state_count_results = {}

print("\n" + "=" * 72)
print(f"前処理モード 'log1p_standard' で複数シード実行を行います")
print(f"固定パラメータ: gamma=4.0, alpha=2.0")
print(f"0値除外機能: {EXCLUDE_ZERO}")
print(f"テスト対象シード: {seeds}")
print("=" * 72 + "\n")

mode = "log1p_standard"
gamma_val, alpha_val = 4.0, 2.0

for kappa_0 in kappa_0_sets:
    print(f"\n{'='*72}")
    print(f"kappa_0={kappa_0} での複数シード実行（{len(seeds)}回）")
    print(f"{'='*72}\n")
    
    state_count_results[kappa_0] = {}
    
    for i, seed in enumerate(seeds, 1):
        print(f"\n>>> 実行 {i}/{len(seeds)}: seed={seed} <<<")
        np.random.seed(seed)
        run_single_experiment(mode, gamma_val, alpha_val, kappa_0, exclude_zero=EXCLUDE_ZERO)
        
        # 結果ディレクトリから最新の state_summary を読み込み
        suffix = "_exclude_zero" if EXCLUDE_ZERO else ""
        results_base = (
            Path(__file__).resolve().parents[1]
            / "result"
            / house_maker
            / f"{house_number}号地"
            / EXPERIMENT_FOLDER_NAME
            / mode
            / f"gamma{gamma_val}_alpha{alpha_val}_kappa{kappa_0}"
        )
        
        state_summary_files = sorted(list(results_base.glob(f"hsmm_state_summary_{house_number}_*.csv")))
        if state_summary_files:
            latest_summary = state_summary_files[-1]
            state_summary = pd.read_csv(latest_summary)
            n_active_states = len(state_summary)
            state_count_results[kappa_0][seed] = n_active_states
            print(f"  結果: {n_active_states} states 発見 (ファイル: {latest_summary.name})")
        else:
            print(f"  警告: state_summary ファイルが見つかりません")
    
    # 状態数の分布をサマリ
    print(f"\n{'-'*72}")
    print(f"kappa_0={kappa_0} での統計結果:")
    print(f"{'-'*72}")
    state_counts = list(state_count_results[kappa_0].values())
    print(f"発見状態数の分布: {sorted(state_counts)}")
    print(f"  平均: {np.mean(state_counts):.1f}")
    print(f"  標準偏差: {np.std(state_counts):.2f}")
    print(f"  最小-最大: {min(state_counts)}-{max(state_counts)}")

print("\n" + "="*72)
print("すべての実行が完了しました")
print("="*72)
