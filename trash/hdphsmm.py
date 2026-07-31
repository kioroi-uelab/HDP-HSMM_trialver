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

house_maker = "大林新星和不動産"  # トヨタホーム , ミサワホーム , 大林新星和不動産　から選択
house_number = "80"   # 無限にあるので、適宜変更してください
# 解析に使いたいカラムをリストで指定（あとで自由に追加・削除できます）
target_columns = [
    '湯消費量（風呂）' 
    # ここに好きなだけカラム名を追加してください
]

# 1.データの読み込み
# コマンドライン引数でファイルパスを指定可能にする
if len(sys.argv) > 1:
    file_path = sys.argv[1]
    print(f"ファイルパス（引数）: {file_path}")
else:
    # デフォルトパス（Gドライブをマウントした場合）
    file_path = f"/mnt/g/マイドライブ/01_研究/02_円山町/1_データ前処理/12_一括処理後データ/{house_maker}/{house_number}号地/{house_number}_30Min.csv"
    print(f"ファイルパス（デフォルト）: {file_path}")

# ファイルが存在しない場合は、ユーザーにパスを入力させる
if not Path(file_path).exists():
    print(f"\n⚠️ ファイルが見つかりません: {file_path}")
    print("\n以下の例から選択してください:")
    print("1. ローカルファイル（例: /home/ioroi/H/HDP-HSMM_trialver/maruyama_hsmm/80_30Min.csv）")
    print("2. Windows パス（例: G:\\マイドライブ\\01_研究\\02_円山町\\...\\80_30Min.csv）")
    print("3. 手動でパスを入力")
    choice = input("\nファイルパスを入力してください: ").strip()
    if choice:
        file_path = choice
        # Windows パスの場合、変換を試みる
        if '\\' in file_path:
            import subprocess
            try:
                # wslpath コマンドでWindows パスをLinuxパスに変換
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

# --- 2. 2024年度（2024-04-01 〜 2025-03-31）の抽出 ---
df['日時'] = pd.to_datetime(df['日時']) # 文字列を日付型に変換
mask = (df['日時'] >= '2024-04-01') & (df['日時'] <= '2025-03-31 23:30:00')
df_2024 = df.loc[mask].copy()

# --- 3. 前処理 ---
# 指定したカラムだけを抜き出す
# ※ NaNは0で埋める（研究目的に応じて 'pad' などに変更検討）
data_raw = df_2024[target_columns].fillna(0).values

print(f"2024年度データ件数: {len(df_2024)}")
print(f"解析対象のカラム数: {data_raw.shape[1]}")

import pyhsmm
#from pyhsmm.util.plot import plot_status

# --- 4. HDP-HSMM モデル設定（共通パラメータ） ---
Nmax = 5  # ドメイン知識に基づく設定：待機（短/長）、お湯張り、足し湯、およびノイズで5状態が妥当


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


def make_preprocessed_data(raw_values, mode):
    # 全モード共通: 負値は0に打ち切る
    nonnegative_values = np.clip(raw_values, a_min=0.0, a_max=None)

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
        # Box-Cox は strictly positive が必要なため、0 を微小値に置換して適用
        transformed = np.where(nonnegative_values <= 0.0, 1e-6, nonnegative_values)
        transformed = PowerTransformer(method="box-cox", standardize=False).fit_transform(transformed)
        scaler = StandardScaler()
    elif mode in {"yeojohnson_standard", "yeo_johnson_standard", "yeo-jonson"}:
        transformed = PowerTransformer(method="yeo-johnson", standardize=False).fit_transform(nonnegative_values)
        scaler = StandardScaler()
    elif mode == "log1p":
        # スケーリングなし
        return np.log1p(nonnegative_values)
    elif mode == "boxcox":
        # Box-Cox は strictly positive が必要なため、0 を微小値に置換して適用
        transformed = np.where(nonnegative_values <= 0.0, 1e-6, nonnegative_values)
        return PowerTransformer(method="box-cox", standardize=False).fit_transform(transformed)
    elif mode in {"yeojohnson", "yeo_johnson", "yeo-jonson_noscale"}:
        # スケーリングなし
        return PowerTransformer(method="yeo-johnson", standardize=False).fit_transform(nonnegative_values)
    else:
        raise ValueError(f"Unknown preprocess mode: {mode}")

    return scaler.fit_transform(transformed)


def save_preprocess_comparison(raw_values, modes, save_path):
    # 1列目を代表として、前処理ごとの分布差を比較する
    fig, axes = plt.subplots(len(modes) + 1, 1, figsize=(9, 2.6 * (len(modes) + 1)), sharex=False)
    if not isinstance(axes, np.ndarray):
        axes = np.asarray([axes])

    clipped_raw = np.clip(raw_values[:, 0], a_min=0.0, a_max=None)
    axes[0].hist(clipped_raw, bins=80, color="tab:gray", alpha=0.85)
    axes[0].set_title("raw (clipped at 0)")
    axes[0].set_ylabel("count")
    axes[0].grid(alpha=0.2)

    for idx, mode in enumerate(modes, start=1):
        transformed = make_preprocessed_data(raw_values, mode)[:, 0]
        axes[idx].hist(transformed, bins=80, color="tab:blue", alpha=0.85)
        axes[idx].set_title(mode)
        axes[idx].set_ylabel("count")
        axes[idx].grid(alpha=0.2)

    axes[-1].set_xlabel(target_columns[0])
    fig.suptitle("Preprocessing Distribution Comparison", y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_single_experiment(preprocess_mode, gamma_val=6.0, alpha_val=3.0, kappa_0=0.05):
    print("=" * 72)
    print(f"前処理モード: {preprocess_mode}")
    print(f"パラメータ: gamma={gamma_val}, alpha={alpha_val}, kappa_0={kappa_0}")

    data_scaled = make_preprocessed_data(data_raw, preprocess_mode)
    obs_dim = data_scaled.shape[1]
    print(f"前処理後の次元数: {obs_dim}")

    # --- 4. HDP-HSMM モデルの設定 ---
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

    # --- 5. 学習 ---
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
    print(f"学習を開始します。最初の1回が出るまで1〜2分程度かかる場合があります... (iters={num_iters})")
    print(f"並列数: {num_procs}")
    if early_stop_enabled:
        print(
            "早期終了: "
            f"window={early_stop_window}, "
            f"rel_tol={early_stop_rel_tol}, "
            f"patience={early_stop_patience}, "
            f"min_iters={min_iters_before_early_stop}"
        )
    print(f"ログ保存先: {log_path}")
    print(f"収束確認図の保存先: {curve_path}")
    print(f"推定結果図の保存先: {plot_path}")

    log_rows = []
    total_start = time.time()
    stable_count = 0
    try:
        for itr in range(1, num_iters + 1):
            iter_start = time.time()
            effective_num_procs = min(num_procs, len(model.states_list))
            model.resample_model(num_procs=effective_num_procs)

            # 現在の全データ列に対する対数尤度
            loglike = float(model.log_likelihood())

            # 実際に使われている潜在状態数（全系列の和集合）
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
                print(
                    f"早期終了: iter={itr}, "
                    f"rel_improvement({early_stop_window})<{early_stop_rel_tol} が "
                    f"{early_stop_patience} 回連続しました。"
                )
                break

            # 途中停止に備えて定期的に保存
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
                if len(log_df) == 1:
                    x = float(log_df["iteration"].iloc[0])
                    plt.xlim(x - 0.5, x + 0.5)
                plt.xlabel("Iteration")
                plt.ylabel("Log Likelihood")
                plt.title("HDP-HSMM Learning Curve")
                plt.grid(alpha=0.3)
                plt.tight_layout()
                plt.savefig(curve_path, dpi=150, bbox_inches="tight")
                plt.close()

                # 途中の推定結果も保存して、途中停止時でも確認できるようにする
                iter_plot_path = results_dir / f"hsmm_result_iter{itr:03d}_{house_number}_{timestamp}.png"
                save_model_plot(model, data_scaled, obs_dim, iter_plot_path, title=f"HDP-HSMM Result (iter {itr})")
                print(f"途中ログを保存しました: iter={itr}")
    except KeyboardInterrupt:
        print("学習が中断されました。途中結果を保存します。")

    if len(log_rows) > 0:
        log_df = pd.DataFrame(log_rows)
        log_df.to_csv(log_path, index=False, encoding="utf-8-sig")
        print(f"学習ログを保存しました: {log_path}")

        plt.figure(figsize=(8, 4.5))
        plt.plot(
            log_df["iteration"],
            log_df["log_likelihood"],
            linewidth=1.8,
            marker="o",
            markersize=5,
        )
        if len(log_df) == 1:
            x = float(log_df["iteration"].iloc[0])
            plt.xlim(x - 0.5, x + 0.5)
        plt.xlabel("Iteration")
        plt.ylabel("Log Likelihood")
        plt.title("HDP-HSMM Learning Curve")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(curve_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"収束確認プロットを保存しました: {curve_path}")
    else:
        print("学習ログはまだありません（iteration 1 前に停止した可能性があります）。")

    # --- 6. 結果の可視化 ---
    save_model_plot(model, data_scaled, obs_dim, plot_path, title="HDP-HSMM Result")
    print(f"推定結果の図を保存しました: {plot_path}")

    # --- 7. State別の要約表（平均値と平均継続時間） ---
    if len(model.states_list) == 0:
        print("State要約の作成をスキップしました（states_list が空です）。")
    else:
        # 時刻刻み（分）をデータから推定。推定できない場合は30分とする。
        time_step_minutes = 30.0
        if "日時" in df_2024.columns and len(df_2024) >= 2:
            dt = df_2024["日時"].sort_values().diff().dropna().dt.total_seconds() / 60.0
            if len(dt) > 0 and np.isfinite(dt.median()):
                time_step_minutes = float(dt.median())

        state_data_sums = {}
        state_data_counts = {}
        state_duration_steps = {}
        state_segment_counts = {}

        # 現在は1系列運用だが、将来の複数系列にも対応できるよう loop で処理
        for idx, s in enumerate(model.states_list):
            stateseq = np.asarray(s.stateseq, dtype=int)
            if idx == 0:
                seq_raw = data_raw
            else:
                seq_raw = np.asarray(s.data)
                if seq_raw.shape[1] != data_raw.shape[1]:
                    continue

            unique_states = np.unique(stateseq)
            for st in unique_states:
                st_int = int(st)
                mask = stateseq == st_int
                st_values = seq_raw[mask]
                if st_values.size == 0:
                    continue

                if st_int not in state_data_sums:
                    state_data_sums[st_int] = st_values.sum(axis=0)
                    state_data_counts[st_int] = st_values.shape[0]
                else:
                    state_data_sums[st_int] += st_values.sum(axis=0)
                    state_data_counts[st_int] += st_values.shape[0]

            if len(stateseq) > 0:
                run_start_flags = np.r_[True, stateseq[1:] != stateseq[:-1]]
                run_starts = np.where(run_start_flags)[0]
                run_states = stateseq[run_starts]
                run_ends = np.r_[run_starts[1:], len(stateseq)]
                run_lengths = run_ends - run_starts

                for st, run_len in zip(run_states, run_lengths):
                    st_int = int(st)
                    state_duration_steps[st_int] = state_duration_steps.get(st_int, 0) + int(run_len)
                    state_segment_counts[st_int] = state_segment_counts.get(st_int, 0) + 1

        summary_rows = []
        for st in sorted(state_data_counts.keys()):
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

        if len(summary_rows) == 0:
            print("State要約の作成をスキップしました（有効なstateが見つかりません）。")
        else:
            state_summary_df = pd.DataFrame(summary_rows).sort_values("state")
            state_summary_df.to_csv(state_summary_path, index=False, encoding="utf-8-sig")
            print(f"State要約表を保存しました: {state_summary_path}")
            print("State要約（先頭5行）:")
            print(state_summary_df.head(5).to_string(index=False))
            
            # --- ヒートマップ生成 ---
            from matplotlib.colors import ListedColormap
            try:
                # 2024年度データと state sequence を結合
                n = min(len(df_2024), len(stateseq))
                plot_df = df_2024.iloc[:n].copy()
                plot_df['state'] = stateseq[:n]
                plot_df['date'] = plot_df['日時'].dt.date
                plot_df['time'] = plot_df['日時'].dt.strftime('%H:%M')
                
                # 日付 x 時刻の状態グリッドを作成
                pivot = plot_df.pivot(index='date', columns='time', values='state')
                
                # 時刻列を00:00, 00:30, ... に並べる
                ordered_times = pd.date_range('00:00', '23:30', freq='30min').strftime('%H:%M')
                pivot = pivot.reindex(columns=ordered_times)
                
                # state を連番インデックスに変換（離散カラーマップ用）
                unique_states_in_data = np.array(sorted(plot_df['state'].dropna().unique()), dtype=int)
                state_to_idx = {s: i for i, s in enumerate(unique_states_in_data)}
                idx_df = pivot.replace(state_to_idx)
                idx_grid = idx_df.to_numpy(dtype=float)
                
                # 可視化用の離散カラーマップ
                base_cmap = plt.cm.get_cmap('tab20', max(len(unique_states_in_data), 1))
                cmap = ListedColormap(base_cmap(np.arange(max(len(unique_states_in_data), 1))))
                cmap.set_bad(color='white')
                
                fig, ax = plt.subplots(figsize=(14, 8))
                im = ax.imshow(idx_grid, aspect='auto', interpolation='nearest', cmap=cmap, origin='upper')
                
                # x軸は時刻（見やすさのため2時間ごと）
                xtick_pos = np.arange(0, len(pivot.columns), 4)
                ax.set_xticks(xtick_pos)
                ax.set_xticklabels([pivot.columns[i] for i in xtick_pos], rotation=45, ha='right')
                
                # y軸は日付（見やすさのため適度に間引き）
                max_yticks = 20
                step = max(1, len(pivot.index) // max_yticks)
                ytick_pos = np.arange(0, len(pivot.index), step)
                ax.set_yticks(ytick_pos)
                ax.set_yticklabels([str(pivot.index[i]) for i in ytick_pos])
                
                ax.set_xlabel('time of day')
                ax.set_ylabel('date')
                ax.set_title(f'State Heatmap (gamma={gamma_val}, alpha={alpha_val}, kappa_0={kappa_0})')
                
                # カラーバーに実state番号を表示
                cbar = fig.colorbar(im, ax=ax, pad=0.01)
                cbar_ticks = np.arange(len(unique_states_in_data))
                cbar.set_ticks(cbar_ticks)
                cbar.set_ticklabels([str(s) for s in unique_states_in_data])
                cbar.set_label('state')
                
                heatmap_path = results_dir / f"hsmm_state_heatmap_{house_number}_{timestamp}.png"
                plt.tight_layout()
                plt.savefig(heatmap_path, dpi=150, bbox_inches='tight')
                plt.close(fig)
                print(f"ヒートマップを保存しました: {heatmap_path}")
                
            except Exception as e:
                print(f"ヒートマップ生成でエラー: {e}")
            
            # --- state sequence を CSV に保存（ヒートマップ作成用）---
            try:
                stateseq = np.asarray(model.states_list[0].stateseq, dtype=int)
                
                # 日時情報の詳細カラムを作成
                datetime_col = df_2024['日時'].values[:len(stateseq)]
                datetime_series = pd.Series(pd.to_datetime(datetime_col))
                
                state_seq_df = pd.DataFrame({
                    'datetime': datetime_col,
                    'date': datetime_series.dt.date,
                    'time': datetime_series.dt.strftime('%H:%M'),
                    'hour': datetime_series.dt.hour,
                    'minute': datetime_series.dt.minute,
                    'day_of_week': datetime_series.dt.day_name(),
                    'time_index': np.arange(len(stateseq)),
                    'state': stateseq,
                })
                state_seq_path = results_dir / f"hsmm_state_sequence_{house_number}_{timestamp}.csv"
                state_seq_df.to_csv(state_seq_path, index=False, encoding="utf-8-sig")
                print(f"State sequence を保存しました: {state_seq_path}")
                print(f"  カラム: datetime, date, time, hour, minute, day_of_week, time_index, state")
                print(f"  先頭5行:")
                print(state_seq_df.head(5).to_string(index=False))
            except Exception as e:
                print(f"State sequence 保存でエラー: {e}")
            
            # --- モデルを pickle で保存---
            try:
                model_path = results_dir / f"hsmm_model_{house_number}_{timestamp}.pkl"
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
                print(f"モデルを保存しました: {model_path}")
            except Exception as e:
                print(f"モデル保存でエラー: {e}")


# ここで比較したい前処理と、HDP-HSMMのパラメータを列挙
preprocess_modes = [
    "log1p_standard",
]

# kappa_0 のパラメータセット（ガウス平均の精度）
# 小さいkappa_0で平均値がデータに自由に合わせやすく、消費量のばらつきを増加
# kappa_0_sets = [0.01, 0.02, 0.03, 0.05]  # 複数パターンテスト用
kappa_0_sets = [0.03]  # ヒートマップ生成用：0.03のみを実行
# ※ gamma=4.0, alpha=2.0 に固定してkappa_0を変動

comparison_dir = (
    Path(__file__).resolve().parents[1]
    / "result"
    / house_maker
    / f"{house_number}号地"
)
comparison_dir.mkdir(parents=True, exist_ok=True)
comparison_path = comparison_dir / "preprocess_distribution_comparison.png"
save_preprocess_comparison(data_raw, preprocess_modes, comparison_path)
print(f"前処理比較図を保存しました: {comparison_path}")

# log1p_standard のみを実行、gamma=4.0, alpha=2.0で複数のkappa_0パターンを試す
mode = "log1p_standard"
gamma_val, alpha_val = 4.0, 2.0

# 複数シードでの安定性確認
seeds = [42, 123, 456, 789, 999, 2024, 2025, 2026]
state_count_results = {}

print("\n" + "=" * 72)
print(f"前処理モード '{mode}' で複数シード実行を行います")
print(f"固定パラメータ: gamma={gamma_val}, alpha={alpha_val}")
print(f"テスト対象シード: {seeds}")
print("=" * 72 + "\n")

for kappa_0 in kappa_0_sets:
    print(f"\n{'='*72}")
    print(f"kappa_0={kappa_0} での複数シード実行（{len(seeds)}回）")
    print(f"{'='*72}\n")
    
    state_count_results[kappa_0] = {}
    
    for i, seed in enumerate(seeds, 1):
        print(f"\n>>> 実行 {i}/{len(seeds)}: seed={seed} <<<")
        
        # シードを設定
        np.random.seed(seed)
        
        # 実験実行
        run_single_experiment(mode, gamma_val, alpha_val, kappa_0)
        
        # 結果ディレクトリから最新の結果を読み込んで状態数を取得
        results_base = (
            Path(__file__).resolve().parents[1]
            / "result"
            / house_maker
            / f"{house_number}号地"
            / mode
            / f"gamma{gamma_val}_alpha{alpha_val}_kappa{kappa_0}"
        )
        
        # 最新の state summary ファイルを探す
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
    print(f"各シードの状態数: {state_counts}")
    
    from collections import Counter
    count_dist = Counter(state_counts)
    print(f"状態数の分布: {dict(count_dist)}")
    print(f"平均状態数: {np.mean(state_counts):.1f}")
    print(f"標準偏差: {np.std(state_counts):.2f}")
    print(f"最頻値: {max(count_dist, key=count_dist.get)} ({count_dist[max(count_dist, key=count_dist.get)]}回)")
    print(f"範囲: {min(state_counts)} - {max(state_counts)}")
    
print(f"\n\n{'='*72}")
print("全実験が完了しました")
print(f"{'='*72}")