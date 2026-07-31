"""
HDP-HSMM Nmax 最適化探索 - 全項目再開実行版
================================================================

目的：
    - 元データ内の数値列を分析対象として自動検出
    - 既存結果がある項目は住宅・Nmax単位で自動スキップ
    - 必要な場合のみ手動の完了済み設定でもスキップ可能

実行：
    cd /home/ioroi/H/HDP-HSMM_trialver/maruyama_hsmm
    /home/ioroi/H/HDP-HSMM_trialver/hsmm_env/bin/python3 hdphsmm_nmax_multi_resume.py

    # 対象住宅を指定する場合（PBSでの分散実行など）
    python hdphsmm_nmax_multi_resume.py --houses 85,92,93,94,95
"""

import argparse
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

np.random.seed(42)

# ================================================================================
# グローバル設定
# ================================================================================
house_maker = "大林新星和不動産"

ZERO_EXCLUSION_THRESHOLD = 0.1
EXCLUDE_ZERO = True
NMAX_VALUES = [20]

FIXED_PARAMS = {
    'gamma': 4.0,
    'alpha': 2.0,
    'kappa_0': 0.03,
}

NUM_SEEDS = 8
RESULT_BASE_DIR = Path(__file__).resolve().parents[1] / "result" / house_maker

# 未指定時（--housesを渡さない場合）に使うデフォルトの対象住宅
# 80〜84号地はローカルで計算済みのため除外
DEFAULT_TARGET_HOUSES = [
    '85','92', '93', '94','95', '96', '97', '98', '99', '100',
    '115', '116', '117', '118', '119','120',
    '121', '122', '123', '124', '125', '126', '127',
    '148', '149', '150', '152', '153', '154', '155', '156', '157', '158', '159', '160',
    '169', '170', '171', '172', '173', '174', '175', '176'
]


def parse_args():
    parser = argparse.ArgumentParser(description="HDP-HSMM Nmax 最適化探索")
    parser.add_argument(
        '--houses',
        type=str,
        default=None,
        help='カンマ区切りの対象住宅番号（例: "85,92,93"）。未指定時はDEFAULT_TARGET_HOUSESを使用',
    )
    return parser.parse_args()


_args = parse_args()
TARGET_HOUSES = (
    [h.strip() for h in _args.houses.split(',') if h.strip()]
    if _args.houses
    else DEFAULT_TARGET_HOUSES
)

# 除外列キーワード
EXCLUDE_KEYWORDS = ['日時', 'Temp','ガス消費量（燃料電池＋熱源機）','熱量(床暖房・追い炊き)']

# ================================================================================
# 計算完了・スキップ定義
# ================================================================================

# 完了済みターゲット（全住宅で終了）
# CSVから自動検出されるターゲット名に合わせる
COMPLETED_TARGETS = [
    '風呂',                                    # 湯消費量（風呂）
    '水栓・シャワー',                          # 湯消費量（水栓・シャワー）
    'ガス消費量燃料電池＋熱源機'               # ガス消費量（燃料電池＋熱源機）
]

# 部分完了ターゲット（特定の住宅から）
# {ターゲット名: (完了済みまでのハウス番号)}
# 例：'ガス消費量燃料電池'は94号地まで完了 → 95号地以降のみ実行
PARTIAL_COMPLETED_TARGETS = {
    'ガス消費量燃料電池': '94'
}


# ================================================================================
# 共通関数群
# ================================================================================

def detect_analysis_targets_from_csv(file_path, exclude_keywords=None):
    """CSVファイルから分析対象となる数値列を自動検出"""
    if exclude_keywords is None:
        exclude_keywords = []

    df = pd.read_csv(file_path, nrows=200)
    targets = []
    seen_columns = set()

    for col in df.columns:
        if any(keyword in col for keyword in exclude_keywords):
            continue
        if col == '日時':
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue

        name = col.replace('湯消費量（', '').replace('（', '').replace('）', '')
        if col not in seen_columns:
            targets.append({'name': name, 'column': col})
            seen_columns.add(col)

    return targets


def normalize_target_key(name):
    """表記ゆれを吸収するための比較用キーを返す"""
    return (
        str(name)
        .replace('（', '')
        .replace('）', '')
        .replace('(', '')
        .replace(')', '')
        .replace('・', '')
        .replace(' ', '')
        .replace('　', '')
    )


def find_matching_target_dirs(house_number, target_name):
    """結果ディレクトリ内でターゲット名に対応する候補を返す"""
    house_dir = RESULT_BASE_DIR / f"{house_number}号地"
    if not house_dir.exists():
        return []

    target_key = normalize_target_key(target_name)
    matched_dirs = []

    for path in house_dir.iterdir():
        if not path.is_dir():
            continue
        if normalize_target_key(path.name) == target_key:
            matched_dirs.append(path)

    return matched_dirs


def has_completed_result_for_nmax(house_number, target_name, nmax, required_seed_count):
    """既存の結果ディレクトリから完了済みかを判定"""
    for target_dir in find_matching_target_dirs(house_number, target_name):
        nmax_dir = target_dir / "nmax_exploration" / f"Nmax{nmax}"

        if not nmax_dir.exists():
            continue

        timestamp_dirs = sorted(
            [path for path in nmax_dir.iterdir() if path.is_dir()],
            key=lambda path: path.name,
            reverse=True,
        )

        for timestamp_dir in timestamp_dirs:
            state_summary_files = list(timestamp_dir.glob('hsmm_state_summary_*.csv'))
            state_sequence_files = list(timestamp_dir.glob('hsmm_state_sequence_*.csv'))
            if len(state_summary_files) >= required_seed_count and len(state_sequence_files) >= required_seed_count:
                return True

    return False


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
                          df_2024=None, results_dir=None, scaler=None, mean_log1p=None,
                          target_columns=None):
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

        log_rows.append({
            'iteration': itr,
            'loglike': loglike,
            'active_states': len(active_states),
            'elapsed': iter_elapsed,
        })

        if itr % 10 == 1 or itr == num_iters:
            print(f"      Iter {itr:02d} | loglike={loglike:.2f} | states={len(active_states)}", flush=True)

        if early_stop_enabled and itr >= min_iters_before_early_stop:
            if prev_loglike is not None:
                rel_change = abs(loglike - prev_loglike) / (abs(prev_loglike) + 1e-10)
                if rel_change < early_stop_rel_tol:
                    stable_count += 1
                    if stable_count >= early_stop_patience:
                        print(f"      早期終了 @ iter={itr}", flush=True)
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

    for state in np.unique(stateseq_full):
        if state not in state_data_sums:
            state_data_sums[state] = 0.0
        if state not in state_duration_steps:
            state_duration_steps[state] = 0
        if state not in state_counts:
            state_counts[state] = 0
        if state not in state_segment_counts:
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
            "state": int(st),
            "n_points": int(count),
            "n_segments": int(seg_count),
            "avg_duration_min": float(avg_duration_minutes),
        }
        for col, val in zip(target_columns, [means_original]):
            row[f"mean_{col}"] = float(val)
        state_summary_rows.append(row)

    if exclude_zero:
        zero_count = np.sum(~mask_nonzero)
        if zero_count > 0:
            zero_run_start_flags = np.r_[True, stateseq_full[1:] != stateseq_full[:-1]]
            zero_run_starts = np.where(zero_run_start_flags & (stateseq_full == 0))[0]

            if len(zero_run_starts) > 0:
                zero_seg_count = len(zero_run_starts)
                total_zero_duration = 0

                for i, start_idx in enumerate(zero_run_starts):
                    if i + 1 < len(zero_run_starts):
                        end_idx = zero_run_starts[i + 1]
                    else:
                        end_idx = len(stateseq_full)
                    duration = end_idx - start_idx
                    total_zero_duration += duration

                avg_zero_duration_minutes = (total_zero_duration / zero_seg_count) * time_step_minutes
            else:
                zero_seg_count = 1
                avg_zero_duration_minutes = zero_count * time_step_minutes

            row_zero = {
                "state": 0,
                "n_points": int(zero_count),
                "n_segments": int(zero_seg_count),
                "avg_duration_min": float(avg_zero_duration_minutes),
            }
            for col in target_columns:
                row_zero[f"mean_{col}"] = 0.0

            state_summary_rows.append(row_zero)

    if len(state_summary_rows) > 0:
        state_summary_df = pd.DataFrame(state_summary_rows).sort_values("state")
        state_summary_path = results_dir / f"hsmm_state_summary_{seed_num:02d}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        state_summary_df.to_csv(state_summary_path, index=False, encoding="utf-8-sig")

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
# メイン処理
# ================================================================================
print("="*80)
print("HDP-HSMM: 全項目再開実行版（既存結果は自動スキップ）")
print("="*80)

# CSVから分析対象列を自動検出
first_house = TARGET_HOUSES[0]
first_file_path = (
    f"/ritmo/kioroi/00data/12_一括処理後データ/"
    f"{house_maker}/{first_house}号地/{first_house}_30Min.csv"
)

ANALYSIS_TARGETS = []

try:
    if Path(first_file_path).exists():
        ANALYSIS_TARGETS = detect_analysis_targets_from_csv(
            first_file_path,
            exclude_keywords=EXCLUDE_KEYWORDS
        )
        print(f"\n📋 分析対象列（数値列を自動検出）:\n")
        for t in ANALYSIS_TARGETS:
            print(f"   - {t['name']}: {t['column']}")
    else:
        print(f"⚠️ 最初のCSVファイルが見つかりません: {first_file_path}")
except Exception as e:
    print(f"⚠️ CSVから自動検出できませんでした: {e}")

if not ANALYSIS_TARGETS:
    print("❌ 分析対象が見つかりません。終了します。")
    exit(1)

print(f"\nテスト対象Nmax: {NMAX_VALUES}")
print(f"各Nmaxでシード数: {NUM_SEEDS}")
print(f"固定パラメータ: γ={FIXED_PARAMS['gamma']}, α={FIXED_PARAMS['alpha']}, κ₀={FIXED_PARAMS['kappa_0']}")
print(f"分析対象列数: {len(ANALYSIS_TARGETS)}")
print(f"\n【計算スキップ設定】")
print(f"  手動完了済み（全住宅）: {', '.join(COMPLETED_TARGETS) if COMPLETED_TARGETS else 'なし'}")
print(f"  手動部分完了: {'; '.join(f'{k}（{v}号地まで）' for k, v in PARTIAL_COMPLETED_TARGETS.items()) if PARTIAL_COMPLETED_TARGETS else 'なし'}")
print(f"  自動スキップ: 結果ディレクトリに {NUM_SEEDS} seed 分の CSV がある場合")
print("="*80)
print()

# ================================================================================
# スキップロジック関数
# ================================================================================
def should_skip_target(target_name, house_number):
    """
    ターゲット・住宅の組み合わせをスキップすべきか判定
    """
    target_key = normalize_target_key(target_name)
    completed_target_keys = {normalize_target_key(name) for name in COMPLETED_TARGETS}

    if target_key in completed_target_keys:
        return True, f"全住宅完了済み"

    for partial_target_name, completed_until in PARTIAL_COMPLETED_TARGETS.items():
        if target_key == normalize_target_key(partial_target_name):
            if int(house_number) <= int(completed_until):
                return True, f"{completed_until}号地まで完了済み"

    return False, ""


# ================================================================================
# 主処理：住宅ループを最外側に変更
# ================================================================================
print(f"\n実行順序: 【住宅 → ターゲット】\n")

for house_number in TARGET_HOUSES:
    print(f"\n{'#'*80}")
    print(f"【{house_number}号地の分析開始】")
    print(f"{'#'*80}\n")

    file_path = (
        f"/ritmo/kioroi/00data/12_一括処理後データ/"
        f"{house_maker}/{house_number}号地/{house_number}_30Min.csv"
    )

    if not Path(file_path).exists():
        print(f"⚠️ ファイルが見つかりません: {file_path}\n")
        continue

    # この住宅のCSVを一度だけ読む
    df = pd.read_csv(file_path)
    df['日時'] = pd.to_datetime(df['日時'])
    mask = (df['日時'] >= '2024-04-01') & (df['日時'] <= '2025-03-31 23:30:00')
    df_2024 = df.loc[mask].copy()

    print(f"ファイル: {file_path}")
    print(f"2024年度データ件数: {len(df_2024)}\n")

    all_nmax_results = {}

    # この住宅について、全ターゲットを処理
    for target_info in ANALYSIS_TARGETS:
        target_name = target_info['name']
        target_columns = [target_info['column']]

        # スキップ判定
        should_skip, reason = should_skip_target(target_name, house_number)
        if should_skip:
            print(f"  ⏭️ [{target_name}] スキップ: {reason}")
            continue

        # 対象列が存在するか確認
        if target_info['column'] not in df_2024.columns:
            print(f"⚠️ 列 '{target_info['column']}' が {house_number}号地のCSVに存在しません。スキップします。")
            continue

        print(f"\n  {'='*76}")
        print(f"  【分析対象: {target_name}】")
        print(f"  {'='*76}")

        data_raw = df_2024[target_columns].fillna(0).values

        print(f"  分析対象: {target_name} ({target_columns[0]})")
        print(f"  データ件数: {len(df_2024)}")

        try:
            data_scaled, mask_nonzero, zero_ratio, scaler, mean_log1p = make_preprocessed_data(
                data_raw, "log1p_standard", exclude_zero=EXCLUDE_ZERO, threshold=ZERO_EXCLUSION_THRESHOLD
            )
        except ValueError as e:
            print(f"  ⚠️ {house_number}号地: {str(e)}")
            print(f"     → このターゲットはスキップします\n")
            continue

        print(f"  ゼロ値比率: {zero_ratio:.1%}")
        print(f"  訓練データサイズ（0値除外後）: {np.sum(mask_nonzero)}")
        print()

        house_nmax_results = {}

        for nmax in NMAX_VALUES:
            if has_completed_result_for_nmax(house_number, target_name, nmax, NUM_SEEDS):
                print(f"  ⏭️ Nmax={nmax} はスキップ: 既存結果あり")
                continue

            print(f"  {'─'*76}")
            print(f"  【Nmax={nmax} での実行】")
            print(f"  {'─'*76}")

            timestamp_main = datetime.now().strftime('%Y%m%d_%H%M%S')
            results_dir = (
                RESULT_BASE_DIR
                / f"{house_number}号地"
                / target_name
                / "nmax_exploration"
                / f"Nmax{nmax}"
                / timestamp_main
            )
            results_dir.mkdir(parents=True, exist_ok=True)

            nmax_seed_results = {}

            for seed in range(NUM_SEEDS):
                print(f"    Seed {seed:02d}/{NUM_SEEDS-1:02d}: ", end="", flush=True)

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
                        mean_log1p=mean_log1p,
                        target_columns=target_columns,
                    )

                    if state_summary is not None:
                        n_active_states = len(state_summary[state_summary['state'] != 0])
                        nmax_seed_results[seed] = n_active_states
                        print(f"✓ {n_active_states} states", flush=True)
                    else:
                        print(f"⚠️ No result", flush=True)

                except Exception as e:
                    print(f"❌ Error: {str(e)}", flush=True)
                    import traceback
                    traceback.print_exc()

            if nmax_seed_results:
                n_states_list = list(nmax_seed_results.values())
                mean_states = np.mean(n_states_list)
                std_states = np.std(n_states_list)
                print(f"\n    ✅ Nmax={nmax} 完了")
                print(f"       活動状態数: 平均={mean_states:.1f} ± {std_states:.1f}")
                print(f"       範囲: {min(n_states_list)}～{max(n_states_list)} states")
                print(f"       結果ディレクトリ: {results_dir}\n")
                house_nmax_results[nmax] = nmax_seed_results
            else:
                print(f"\n    ⚠️ Nmax={nmax} で結果が生成されませんでした\n")

        # このターゲットの結果を保存
        all_nmax_results[target_name] = house_nmax_results

    # この住宅について、全ターゲットのサマリーテーブルを表示
    if all_nmax_results:
        print(f"\n{'='*80}")
        print(f"✅ 【{house_number}号地】すべてのターゲット処理が完了しました")
        print(f"{'='*80}\n")

        # ターゲットごとのサマリー表示
        for target_name, nmax_results in all_nmax_results.items():
            if not nmax_results:
                continue

            print(f"\n📊 【{house_number}号地 - {target_name}】結果サマリー\n")
            print(f"{'─'*85}")
            print(f"Nmax  | Seed 0～7 での活動状態数                              | 平均    | 標準偏差")
            print(f"──────┼──────────────────────────────────────────────────────┼─────────┼──────────")

            for nmax in NMAX_VALUES:
                if nmax in nmax_results:
                    results = nmax_results[nmax]
                    n_states = [results.get(seed, "?") for seed in range(NUM_SEEDS)]
                    states_str = ', '.join([str(n) for n in n_states])
                    valid_states = [n for n in n_states if isinstance(n, int)]
                    if valid_states:
                        mean_n = np.mean(valid_states)
                        std_n = np.std(valid_states)
                        print(f"{nmax:4d}  | {states_str:50s} | {mean_n:7.1f} | {std_n:8.2f}")
                    else:
                        print(f"{nmax:4d}  | {states_str:50s} | {'N/A':>7s} | {'N/A':>8s}")

            print(f"{'─'*85}\n")

print("\n" + "="*80)
print("✅ 全住宅・全ターゲットの処理が完了しました")
print("="*80)
