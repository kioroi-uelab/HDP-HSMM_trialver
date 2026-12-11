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

    # 対象年度を指定する場合（未指定時は2024年度。2024年度以外は
    # result/{house_maker}_FY{年度}/ に出力先が分かれる）
    python hdphsmm_nmax_multi_resume.py --fiscal-year 2022

    # シード数を増やしてローカルで回す場合（例: 100シード・同時18プロセス）。
    # シード数が8以外のときは result/{house_maker}_FY{年度}_seed{シード数}/ に
    # 出力し、既存の8シード結果とは混ざらない。
    python hdphsmm_nmax_multi_resume.py --fiscal-year 2025 --num-seeds 100 --n-jobs 18

出力（1項目＝タイムスタンプフォルダ1つ）：
    hsmm_state_summary_XX_*.csv   シードごとの状態サマリー
    hsmm_state_sequence_all.csv   全シードの状態系列（列: datetime, time_index, seed_00, seed_01, ...）
    ※ 以前の結果はシードごとの hsmm_state_sequence_XX_*.csv。完了判定・DBSCANは両形式に対応

    # 入力データの場所（既定はローカルのGoogleドライブ同期パス /mnt/d/...）
    # maestroで回す場合は --data-root /ritmo/kioroi/00data/12_一括処理後データ
"""

import os

# シード単位でプロセス並列するため、各プロセス内のBLAS/OpenMPは1スレッドに固定する。
# これをしないと 同時プロセス数 × BLASスレッド数 がCPU数を大きく超えて逆に遅くなる。
# numpy の import より前に設定する必要がある。
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import pandas as pd
import numpy as np
import time
import traceback
import shutil
from datetime import datetime
from pathlib import Path
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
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

DEFAULT_NUM_SEEDS = 8

# 全シードの状態系列をまとめて保存するファイル名（まとめ/run_state_matching_dbscan.py と合わせる）
COMBINED_SEQUENCE_FILENAME = "hsmm_state_sequence_all.csv"

# リトライを使い切っても失敗したシードの一覧。完了判定では「成功シード＋ここに載ったシード」を数える
# （データ点数が1〜2点の項目などは約半数のシードが必ず失敗し、そのままだと再開のたびに
#   同じ項目を延々と計算し直してしまうため）。
FAILED_SEEDS_FILENAME = "failed_seeds.txt"
PERMANENT_FAILURE_PREFIX = "[PERMANENT] "

# 入力CSVの置き場所（{DATA_ROOT}/{house_maker}/{号地}号地/{号地}_30Min.csv）
LOCAL_DATA_ROOT = "/mnt/d/マイドライブ/01_研究/02_円山町/1_データ前処理/12_一括処理後データ"
MAESTRO_DATA_ROOT = "/ritmo/kioroi/00data/12_一括処理後データ"

# 状態の最大継続ステップ数（30分×48=24時間）。指定しないと継続時間が無限大まで許容され、
# 計算コストが爆発的に増える（GROWI: [HDP-HSMM] 実装の改善 参照）。
HSMM_TRUNC_STEPS = 48

# データ点数が極端に少ないと、pyhsmm内部（sample_forwards）が短い系列で
# 数値的に不安定になり degenerate な結果（assert not (0 == stateseq).all()）
# で落ちることがある。ただし実データでは10点程度でも大半のseedが成功する
# ケースがあったため、点数による一律スキップはせず、下記のリトライのみで対応する。
# 特定のseedで再現すると np.random.seed が決定的なため何度再投入しても
# 同じseedが同じように失敗し続けるので、失敗時は乱数シードを変えて
# このseed分だけリトライする（試行回数の上限）。
MAX_SEED_RETRIES = 5

# ワーカー1つあたりのメモリ（データ領域）上限。詳細は _limit_worker_memory を参照。
WORKER_MEMORY_LIMIT_GB = 1.2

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
    parser.add_argument(
        '--fiscal-year',
        type=int,
        default=2024,
        help='分析対象の年度（4月始まり、例: 2021,2022,2023,2024,2025）。'
             '{年度}-04-01 〜 {年度+1}-03-31 のデータを対象にする',
    )
    parser.add_argument(
        '--num-seeds',
        type=int,
        default=DEFAULT_NUM_SEEDS,
        help=f'1項目あたりのシード数（既定: {DEFAULT_NUM_SEEDS}）',
    )
    parser.add_argument(
        '--n-jobs',
        type=int,
        default=None,
        help='同時に走らせるプロセス数。未指定時は min(シード数, CPU数-4, メモリ量から決まる上限)。'
             '1プロセスあたり約0.3〜0.5GBのメモリを使うので、メモリ量にも注意',
    )
    parser.add_argument(
        '--result-root',
        type=str,
        default=None,
        help='結果の保存先フォルダ。指定するとその下に {house_maker}_FY{年度}/ を作って保存する。'
             '未指定時はリポジトリの result/ 配下（シード数・年度に応じた名前）',
    )
    parser.add_argument(
        '--data-root',
        type=str,
        default=LOCAL_DATA_ROOT,
        help=f'入力CSVのルート（既定: ローカルのGoogleドライブ。maestroでは {MAESTRO_DATA_ROOT}）',
    )
    return parser.parse_args()


_args = parse_args()
TARGET_HOUSES = (
    [h.strip() for h in _args.houses.split(',') if h.strip()]
    if _args.houses
    else DEFAULT_TARGET_HOUSES
)
FISCAL_YEAR = _args.fiscal_year
FY_START = f"{FISCAL_YEAR}-04-01"
FY_END = f"{FISCAL_YEAR + 1}-03-31 23:30:00"

NUM_SEEDS = _args.num_seeds
if NUM_SEEDS < 1:
    raise SystemExit("--num-seeds は1以上を指定してください")

def _default_n_jobs(num_seeds):
    """CPU数とメモリ量の両方から、安全な同時プロセス数の既定値を決める。
    1プロセスあたり約0.5GB（実運用で常時約0.27GB、1年分の大きい項目ではさらに増え、7.8GB環境で
    15プロセスだとOOMで強制終了された実績あり）と見積もり、
    搭載メモリの6割までに収める。"""
    by_cpu = max(1, (os.cpu_count() or 1) - 4)
    try:
        total_gb = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1024**3
        by_mem = max(1, int(total_gb * 0.6 / 0.5))
    except (ValueError, OSError, AttributeError):
        by_mem = by_cpu
    return min(num_seeds, by_cpu, by_mem)


N_JOBS = _args.n_jobs if _args.n_jobs else _default_n_jobs(NUM_SEEDS)
DATA_ROOT = _args.data_root

# 2024年度は既存の出力先（result/{house_maker}）をそのまま使う（後方互換・既存結果を保持）。
# それ以外の年度は年度ごとに別ディレクトリへ出力し、混在しないようにする。
# シード数が既定(8)以外のときは、年度に関わらず _seed{N} 付きの別ディレクトリに出力する
# （既存の8シード結果と同じ Nmax20/ 配下に混ざり、後段スクリプトが取り違えるのを防ぐため）。
_RESULT_ROOT = Path(__file__).resolve().parents[1] / "result"
if _args.result_root:
    # 保存先を明示した場合は、その下に年度ごとのフォルダを作る（シード数・年度による命名の例外なし）
    RESULT_BASE_DIR = Path(_args.result_root).expanduser().resolve() / f"{house_maker}_FY{FISCAL_YEAR}"
elif NUM_SEEDS != DEFAULT_NUM_SEEDS:
    RESULT_BASE_DIR = _RESULT_ROOT / f"{house_maker}_FY{FISCAL_YEAR}_seed{NUM_SEEDS}"
elif FISCAL_YEAR == 2024:
    RESULT_BASE_DIR = _RESULT_ROOT / house_maker
else:
    RESULT_BASE_DIR = _RESULT_ROOT / f"{house_maker}_FY{FISCAL_YEAR}"

# 除外列キーワード
EXCLUDE_KEYWORDS = ['日時', 'Temp','ガス消費量（燃料電池＋熱源機）','熱量(床暖房・追い炊き)']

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
            n_failed = count_failed_seeds(timestamp_dir)
            if len(state_summary_files) + n_failed < required_seed_count:
                continue
            # 状態系列は新形式（1ファイルにまとめたもの）と旧形式（シードごと）の両方を認める
            if count_seeds_in_combined_sequence(timestamp_dir / COMBINED_SEQUENCE_FILENAME) + n_failed >= required_seed_count:
                return True
            if n_failed >= required_seed_count:
                return True  # 全シードが恒久的に失敗した項目（計算しても結果が出ない）
            if len(list(timestamp_dir.glob('hsmm_state_sequence_[0-9]*.csv'))) >= required_seed_count:
                return True

    return False


def remove_incomplete_runs(house_number, target_name, nmax):
    """この項目の未完了の実行フォルダを削除し、削除したフォルダ名を返す。

    has_completed_result_for_nmax が False のとき（＝完了したフォルダが1つもないとき）だけ呼ぶ。
    安全のため、このスクリプトが書くファイル（サマリー・まとめた状態系列・失敗シード一覧）
    しか入っていないフォルダに限って消す。DBSCANの出力などが入ったフォルダには触れない。
    """
    own_files = ('hsmm_state_summary_', COMBINED_SEQUENCE_FILENAME, FAILED_SEEDS_FILENAME)
    removed = []
    for target_dir in find_matching_target_dirs(house_number, target_name):
        nmax_dir = target_dir / "nmax_exploration" / f"Nmax{nmax}"
        if not nmax_dir.exists():
            continue
        for timestamp_dir in [p for p in nmax_dir.iterdir() if p.is_dir()]:
            files = [p.name for p in timestamp_dir.iterdir()]
            if all(name.startswith(own_files) for name in files):
                shutil.rmtree(timestamp_dir, ignore_errors=True)
                removed.append(timestamp_dir.name)
    return removed


def count_failed_seeds(timestamp_dir):
    """恒久的に失敗したシードの数（failed_seeds.txt の行数）"""
    path = timestamp_dir / FAILED_SEEDS_FILENAME
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding='utf-8').splitlines() if line.strip())


def count_seeds_in_combined_sequence(path):
    """まとめた状態系列CSVのヘッダーから、含まれるシード列（seed_XX）の数を数える"""
    if not path.exists():
        return 0
    with open(path, encoding='utf-8-sig') as f:
        header = f.readline().strip().split(',')
    return sum(1 for col in header if col.startswith('seed_'))


def write_combined_sequence(results_dir, df_fy, seed_sequences, n_points):
    """全シードの状態系列を1ファイル（列: datetime, time_index, seed_00, seed_01, ...）にまとめて保存する。

    以前はシードごとに hsmm_state_sequence_XX_*.csv を出していたが、日時など全シード共通の列を
    毎回書くため100シードだと1項目約100MBになる。共通列を1回だけ書く形にして約1/20に抑える。
    書き込み途中で中断しても完了扱いにならないよう、一時ファイルに書いてから名前を変える。
    """
    columns = {
        'datetime': df_fy['日時'].values[:n_points],
        'time_index': np.arange(n_points),
    }
    for seed in sorted(seed_sequences):
        columns[f'seed_{seed:02d}'] = seed_sequences[seed]
    out_path = results_dir / COMBINED_SEQUENCE_FILENAME
    tmp_path = results_dir / (COMBINED_SEQUENCE_FILENAME + '.tmp')
    pd.DataFrame(columns).to_csv(tmp_path, index=False, encoding='utf-8-sig')
    tmp_path.replace(out_path)
    return out_path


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
                          df_fy=None, results_dir=None, scaler=None, mean_log1p=None,
                          target_columns=None, rng_seed=None):
    """HDP-HSMM 学習 + 後処理"""

    np.random.seed(rng_seed if rng_seed is not None else seed_num * 1000 + 42)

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
    early_stop_enabled = True
    early_stop_window = 10
    early_stop_rel_tol = 2.5e-3
    early_stop_patience = 4
    min_iters_before_early_stop = 25

    model.add_data(data_scaled, trunc=HSMM_TRUNC_STEPS)

    log_rows = []
    total_start = time.time()
    stable_count = 0
    prev_loglike = None

    for itr in range(1, num_iters + 1):
        iter_start = time.time()
        # states_listが常に1本のため、resample_states側の並列化は意味がない。
        # 並列化は呼び出し元（8シードのjoblib並列）で行うので、ここは0で直接実行する。
        model.resample_model(num_procs=0)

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
        # state=0はゼロ区間専用に予約し、モデルが推定した状態と衝突しないよう+1する
        # （GROWI: [HDP-HSMM] 実装の改善 参照）。
        stateseq = stateseq + 1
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

        if scaler is not None and mean_log1p is not None:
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

        # 状態系列はシードごとに書かず、呼び出し元で全シード分を1ファイルにまとめて書く
        return state_summary_df, stateseq_full

    return None, None


def _limit_worker_memory():
    """ワーカープロセス1つが確保できるメモリ（データ領域）に上限を設ける。

    まれに pyhsmm の sample_crp_tablecounts で遷移回数の合計が壊れた値になり、
    np.random.random(合計) で数GBを一度に確保しようとすることがある（負になると ValueError）。
    上限がないとOSのOOMキラーにワーカーごと強制終了され、項目全体が失敗していた。
    上限を設けると MemoryError になるので、ほかの数値エラーと同じく乱数を変えてリトライできる。
    通常のワーカーはピークでも約0.6GB（1年分17,568点の項目を含む）なので、その2倍程度にしている。
    """
    try:
        import resource
        limit = int(WORKER_MEMORY_LIMIT_GB * 1024**3)
        soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        resource.setrlimit(resource.RLIMIT_DATA, (limit, hard))
    except (ImportError, ValueError, OSError):
        pass


def _run_seed_safe(seed, nmax, gamma_val, alpha_val, kappa_0, exclude_zero,
                    data_scaled, mask_nonzero, df_fy, results_dir, scaler,
                    mean_log1p, target_columns):
    """run_single_experimentを例外安全にラップする（joblibの並列ワーカーから呼ぶため）。

    pyhsmm内部のAssertionError（短い/疎なデータでの数値的不安定性）は、
    乱数シードを変えれば別の経路を通って成功することがあるため、
    このseed番号のファイル名・識別子は変えずに乱数シードだけ振り直してリトライする。
    rng_seedにその都度の実行時刻由来のnonceを混ぜているのは、実行のたびに
    毎回まったく同じ5パターンをリトライして同じ結果に固定されてしまう
    （seed・attempt番号だけでは完全に決定的なため）のを避けるため。
    """
    _limit_worker_memory()
    run_nonce = time.time_ns() % 1_000_000
    last_traceback = None
    for attempt in range(MAX_SEED_RETRIES):
        rng_seed = seed * 1000 + 42 + attempt * 7919 + run_nonce
        try:
            state_summary, stateseq_full = run_single_experiment(
                seed, nmax, gamma_val, alpha_val, kappa_0,
                exclude_zero=exclude_zero, data_scaled=data_scaled, mask_nonzero=mask_nonzero,
                df_fy=df_fy, results_dir=results_dir, scaler=scaler, mean_log1p=mean_log1p,
                target_columns=target_columns, rng_seed=rng_seed,
            )
            if state_summary is not None:
                n_active_states = len(state_summary[state_summary['state'] != 0])
                return seed, n_active_states, None, stateseq_full.astype(np.int16)
            return seed, None, None, None
        except (AssertionError, ValueError, FloatingPointError, np.linalg.LinAlgError, MemoryError) as e:
            # AssertionError: 短い/疎なデータでの degenerate な状態系列
            # ValueError: sample_crp_tablecounts 内の "negative dimensions are not allowed" など、
            #             まれに起きる数値的な破綻（100シード化で大きい項目でも観測された）
            # MemoryError: 同じく sample_crp_tablecounts で遷移回数の合計が異常に大きくなり、
            #             数GBを確保しようとしたもの（_limit_worker_memory の上限で止めたもの）
            last_traceback = traceback.format_exc()
            if attempt < MAX_SEED_RETRIES - 1:
                print(f"    Seed {seed:02d}: {type(e).__name__}のため乱数シードを変えてリトライ "
                      f"({attempt + 1}/{MAX_SEED_RETRIES})", flush=True)
            continue
        except Exception:
            return seed, None, traceback.format_exc(), None
    # リトライを使い切っても失敗した（データ点数が1〜2点の項目などで起きる）。
    # 何度やり直しても同じになりやすいので、呼び出し元で「恒久的な失敗」として記録する。
    return seed, None, PERMANENT_FAILURE_PREFIX + last_traceback, None


# ================================================================================
# メイン処理
# ================================================================================
print("="*80)
print("HDP-HSMM: 全項目再開実行版（既存結果は自動スキップ）")
print("="*80)

# CSVから分析対象列を自動検出
first_house = TARGET_HOUSES[0]
first_file_path = f"{DATA_ROOT}/{house_maker}/{first_house}号地/{first_house}_30Min.csv"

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

print(f"\n対象年度: {FISCAL_YEAR}年度（{FY_START} 〜 {FY_END}）")
print(f"出力先: {RESULT_BASE_DIR}")
print(f"テスト対象Nmax: {NMAX_VALUES}")
print(f"各Nmaxでシード数: {NUM_SEEDS}（同時実行プロセス数: {N_JOBS}）")
print(f"入力データ: {DATA_ROOT}")
print(f"固定パラメータ: γ={FIXED_PARAMS['gamma']}, α={FIXED_PARAMS['alpha']}, κ₀={FIXED_PARAMS['kappa_0']}")
print(f"分析対象列数: {len(ANALYSIS_TARGETS)}")
print(f"\n【計算スキップ設定】")
print(f"  自動スキップ: 結果ディレクトリに {NUM_SEEDS} seed 分の CSV がある場合")
print("="*80)
print()

# ================================================================================
# 主処理：住宅ループを最外側に変更
# ================================================================================
print(f"\n実行順序: 【住宅 → ターゲット】\n")

for house_number in TARGET_HOUSES:
    print(f"\n{'#'*80}")
    print(f"【{house_number}号地の分析開始】")
    print(f"{'#'*80}\n")

    file_path = f"{DATA_ROOT}/{house_maker}/{house_number}号地/{house_number}_30Min.csv"

    if not Path(file_path).exists():
        print(f"⚠️ ファイルが見つかりません: {file_path}\n")
        continue

    # この住宅のCSVを一度だけ読む
    df = pd.read_csv(file_path)
    df['日時'] = pd.to_datetime(df['日時'])
    mask = (df['日時'] >= FY_START) & (df['日時'] <= FY_END)
    df_fy = df.loc[mask].copy()

    print(f"ファイル: {file_path}")
    print(f"{FISCAL_YEAR}年度データ件数: {len(df_fy)}\n")

    if len(df_fy) == 0:
        # 号地によっては計測開始が対象年度より後の場合があり、その年度のデータが
        # 0件になることがある。0件のままmake_preprocessed_data等に渡すと
        # ゼロ除算（FloatingPointError）でプロセスごと落ちてしまうため、
        # ここで早期にスキップする（この号地の以降のターゲットも全てスキップ）。
        print(f"⚠️ {house_number}号地: {FISCAL_YEAR}年度のデータが存在しないためスキップします\n")
        continue

    all_nmax_results = {}

    # この住宅について、全ターゲットを処理
    for target_info in ANALYSIS_TARGETS:
        target_name = target_info['name']
        target_columns = [target_info['column']]

        # 対象列が存在するか確認
        if target_info['column'] not in df_fy.columns:
            print(f"⚠️ 列 '{target_info['column']}' が {house_number}号地のCSVに存在しません。スキップします。")
            continue

        print(f"\n  {'='*76}")
        print(f"  【分析対象: {target_name}】")
        print(f"  {'='*76}")

        data_raw = df_fy[target_columns].fillna(0).values

        print(f"  分析対象: {target_name} ({target_columns[0]})")
        print(f"  データ件数: {len(df_fy)}")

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

            # 未完了のまま残った以前の実行フォルダ（想定外のエラーでシードが欠けたもの）を消す。
            # 残すと、作り直した結果と合わせて同じ項目のフォルダが2つになり、DBSCANが二重に処理してしまう。
            removed = remove_incomplete_runs(house_number, target_name, nmax)
            if removed:
                print(f"  🧹 未完了の以前の結果フォルダを削除: {', '.join(removed)}")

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

            # 各シードは互いに独立なので、シード単位でプロセス並列実行する
            # （resample_model内部の並列化はstates_listが1本しかなく機能しないため無効化済み）。
            # シード数をそのままプロセス数にすると100シード時にメモリが溢れるため、N_JOBSで上限を設ける。
            item_start = time.time()
            print(f"    {NUM_SEEDS}シードを{N_JOBS}プロセスで並列実行中...", flush=True)
            try:
                seed_results = Parallel(n_jobs=N_JOBS)(
                    delayed(_run_seed_safe)(
                        seed, nmax,
                        FIXED_PARAMS['gamma'], FIXED_PARAMS['alpha'], FIXED_PARAMS['kappa_0'],
                        EXCLUDE_ZERO, data_scaled, mask_nonzero, df_fy, results_dir,
                        scaler, mean_log1p, target_columns,
                    )
                    for seed in range(NUM_SEEDS)
                )
            except Exception:
                # ワーカーがメモリ不足でOSに強制終了される（TerminatedWorkerError）などで並列実行ごと
                # 失敗した場合、以前はプロセス全体が落ちてその年度の残り全住宅が未計算のまま終わっていた。
                # この項目だけ書きかけの結果を消して次へ進み、次回の再実行で計算し直す。
                print(f"    ❌ 並列実行が異常終了したため、この項目はスキップします（次回の再実行で計算されます）:\n"
                      f"{traceback.format_exc()}", flush=True)
                shutil.rmtree(results_dir, ignore_errors=True)
                continue

            seed_sequences = {}
            permanently_failed = []
            verbose_seeds = NUM_SEEDS <= 10  # シード数が多いときは成功行を省略し、失敗だけ表示する
            for seed, n_active_states, error_traceback, stateseq_full in sorted(seed_results, key=lambda x: x[0]):
                if error_traceback is not None:
                    if error_traceback.startswith(PERMANENT_FAILURE_PREFIX):
                        permanently_failed.append(seed)
                    print(f"    Seed {seed:02d}/{NUM_SEEDS-1:02d}: ❌ Error:\n{error_traceback}", flush=True)
                elif n_active_states is not None:
                    nmax_seed_results[seed] = n_active_states
                    seed_sequences[seed] = stateseq_full
                    if verbose_seeds:
                        print(f"    Seed {seed:02d}/{NUM_SEEDS-1:02d}: ✓ {n_active_states} states", flush=True)
                else:
                    print(f"    Seed {seed:02d}/{NUM_SEEDS-1:02d}: ⚠️ No result", flush=True)

            if seed_sequences:
                n_points = len(next(iter(seed_sequences.values())))
                write_combined_sequence(results_dir, df_fy, seed_sequences, n_points)

            if permanently_failed:
                (results_dir / FAILED_SEEDS_FILENAME).write_text(
                    ''.join(f"{s}\n" for s in permanently_failed), encoding='utf-8')
                print(f"    ⚠️ リトライ上限まで失敗したシード: {len(permanently_failed)}個 → {FAILED_SEEDS_FILENAME} に記録", flush=True)

            if nmax_seed_results:
                n_states_list = list(nmax_seed_results.values())
                mean_states = np.mean(n_states_list)
                std_states = np.std(n_states_list)
                print(f"\n    ✅ Nmax={nmax} 完了")
                print(f"       活動状態数: 平均={mean_states:.1f} ± {std_states:.1f}")
                print(f"       範囲: {min(n_states_list)}～{max(n_states_list)} states")
                print(f"       成功シード: {len(nmax_seed_results)}/{NUM_SEEDS}")
                print(f"       所要時間: {(time.time() - item_start) / 60:.1f} 分")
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
            print(f"Nmax  | Seed 0～{NUM_SEEDS - 1} での活動状態数                              | 平均    | 標準偏差")
            print(f"──────┼──────────────────────────────────────────────────────┼─────────┼──────────")

            for nmax in NMAX_VALUES:
                if nmax in nmax_results:
                    results = nmax_results[nmax]
                    n_states = [results.get(seed, "?") for seed in range(NUM_SEEDS)]
                    if NUM_SEEDS <= 10:
                        states_str = ', '.join([str(n) for n in n_states])
                    else:
                        # シード数が多いと1行に収まらないので、状態数ごとの件数で表示する
                        valid = [n for n in n_states if isinstance(n, int)]
                        counts = {k: valid.count(k) for k in sorted(set(valid))}
                        states_str = ' '.join(f"{k}:{v}" for k, v in counts.items())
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
