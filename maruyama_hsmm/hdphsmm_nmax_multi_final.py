"""
HDP-HSMM Nmax 最適化探索 - 複数Nmax値での検証（最終版）
================================================================

基づく: hdphsmm_exclude_zero_optimized.py（実績のある実装）
修正: メインループを複数Nmaxのループで囲む

実行：
  cd /home/ioroi/H/HDP-HSMM_trialver/maruyama_hsmm
  /home/ioroi/H/HDP-HSMM_trialver/hsmm_env/bin/python3 hdphsmm_nmax_multi_final.py

所要時間：約2～3時間（Nmax×8シード = 40回の学習）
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

# 分析対象列の定義
# ⚠️ 風呂（湯消費量（風呂））は実行済みなので、それ以外を分析対象に
ANALYSIS_TARGETS = [
    # {'name': '風呂', 'column': '湯消費量（風呂）'},  # ← 実行済み（コメントアウト）
    {'name': 'ガス消費量（燃料電池＋熱源機）', 'column': 'ガス消費量（燃料電池＋熱源機）'},
    # 以下、其他の項目があれば追加可能（CSVから自動検出する場合も下記参照）
]

# 【新機能】CSVから自動検出される追加項目（後処理で動的に追加）
# 下記の関数を実行時に呼び出すことで、CSVの全列を分析対象にできます
# detect_analysis_targets_from_csv() を参照

ZERO_EXCLUSION_THRESHOLD = 0.1
EXCLUDE_ZERO = True

# nmaxは20で固定
NMAX_VALUES = [ 20]

# 固定パラメータ
FIXED_PARAMS = {
    'gamma': 4.0,
    'alpha': 2.0,
    'kappa_0': 0.03,
}

NUM_SEEDS = 8
# 全44住宅を処理（風呂は既完了、水栓シャワーを新規実行）
TARGET_HOUSES = [
    # '80','81', '82', '83',
     '84', '85',
    '92', '93', '95', '96', '97', '98', '99', '100',
    '115', '116', '117', '118', '119',
    '121', '122', '123', '124', '125', '126', '127',
    '148', '149', '150', '151', '152', '153', '154', '155', '156', '157', '158', '159', '160',
    '169', '170', '171', '172', '173', '174', '175', '176'
]

# ================================================================================
# 共通関数群
# ================================================================================

def detect_analysis_targets_from_csv(file_path, exclude_keywords=None):
    """
    CSVファイルから分析対象列を自動検出
    
    Parameters:
    -----------
    file_path : str
        CSV ファイルパス
    exclude_keywords : list
        除外する列名のキーワード（例：['日時', '風呂']）
    
    Returns:
    --------
    list: [{'name': str, 'column': str}, ...]
    """
    if exclude_keywords is None:
        exclude_keywords = []
    
    df = pd.read_csv(file_path)
    targets = []
    
    for col in df.columns:
        # 除外キーワードをチェック
        if any(keyword in col for keyword in exclude_keywords):
            continue
        
        # 「湯消費量」など分析対象っぽいカラムを抽出
        if '消費量' in col or '消費' in col or col.endswith('(L)') or col.endswith('(Wh)'):
            # 日時以外
            if col != '日時':
                # 目立つ名前を生成
                name = col.replace('湯消費量（', '').replace('（', '').replace('）', '')
                targets.append({'name': name, 'column': col})
    
    return targets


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
    
    # 重要: 復元後の全状態も初期化（特に state=0）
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

    # ======================================================================
    # state=0（ゼロ値）の統計情報を追加
    # ======================================================================
    if exclude_zero:
        zero_count = np.sum(~mask_nonzero)
        if zero_count > 0:
            # ゼロ値の連続区間を検出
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
# メイン処理：複数Nmaxのループで複数住宅を処理
# ================================================================================
print("="*80)
print("HDP-HSMM: 複数Nmax値での状態安定性検証（複数分析ターゲット対応）")
print("="*80)

# 【自動検出オプション】
# コメントアウトを外すと、CSVから全列を自動検出
# 最初の住宅のファイルから列を取得して、手動定義に追加
first_house = TARGET_HOUSES[0]
first_file_path = f"/mnt/d/マイドライブ/01_研究/02_円山町/1_データ前処理/12_一括処理後データ/{house_maker}/{first_house}号地/{first_house}_30Min.csv"

try:
    if Path(first_file_path).exists():
        detected_targets = detect_analysis_targets_from_csv(
            first_file_path,
            exclude_keywords=['日時', '風呂', '水栓', 'ガス使用量', '熱量', 'Temp', 'EF', 'PV', '蓄電池', 'EV', '照明', 'コンセント']  # 水栓・ガス関連の自動検出を避ける
        )
        print(f"\n📋 CSVから自動検出された分析対象:\n")
        for t in detected_targets:
            print(f"   - {t['name']}: {t['column']}")
        
        # 手動定義と合併（重複は避ける）
        existing_columns = {t['column'] for t in ANALYSIS_TARGETS}
        for t in detected_targets:
            if t['column'] not in existing_columns:
                ANALYSIS_TARGETS.append(t)
                print(f"   ✓ {t['name']} を追加しました")
except Exception as e:
    print(f"⚠️ CSVから自動検出できませんでした: {e}")
    print(f"   手動定義のみを使用: {[t['name'] for t in ANALYSIS_TARGETS]}")

print(f"\nテスト対象Nmax: {NMAX_VALUES}")
print(f"各Nmaxでシード数: {NUM_SEEDS} 件（合計 {len(NMAX_VALUES)*NUM_SEEDS} 回の学習）")
print(f"固定パラメータ: γ={FIXED_PARAMS['gamma']}, α={FIXED_PARAMS['alpha']}, κ₀={FIXED_PARAMS['kappa_0']}")
print(f"分析対象: {', '.join([t['name'] for t in ANALYSIS_TARGETS])}")
print("="*80)
print()

# 全分析ターゲットに対してループ
for target_info in ANALYSIS_TARGETS:
    target_columns = [target_info['column']]
    target_name = target_info['name']
    
    print(f"\n{'#'*80}")
    print(f"【分析対象: {target_name}】")
    print(f"{'#'*80}\n")
    
    # 全結果の統計を記録
    all_nmax_results = {}

    for house_number in TARGET_HOUSES:
        print(f"\n{'='*80}")
        print(f"【{house_number}号地の分析開始】")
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
        
        print(f"ファイル: {file_path}")
        print(f"分析対象: {target_name} ({target_columns[0]})")
        print(f"2024年度データ件数: {len(df_2024)}")
        
        # 前処理（1回のみ）
        try:
            data_scaled, mask_nonzero, zero_ratio, scaler, mean_log1p = make_preprocessed_data(
                data_raw, "log1p_standard", exclude_zero=EXCLUDE_ZERO, threshold=ZERO_EXCLUSION_THRESHOLD
            )
        except ValueError as e:
            print(f"⚠️ {house_number}号地: {str(e)}")
            print(f"   → このデータはスキップします\n")
            continue
        
        print(f"ゼロ値比率: {zero_ratio:.1%}")
        print(f"訓練データサイズ（0値除外後）: {np.sum(mask_nonzero)}")
        print()
        
        house_nmax_results = {}
        
        # ===============================
        # 各Nmaxでの実行
        # ===============================
        for nmax in NMAX_VALUES:
            print(f"{'─'*80}")
            print(f"【Nmax={nmax} での実行】")
            print(f"{'─'*80}")
            
            # 結果保存ディレクトリ作成（ターゲット列名を含める）
            timestamp_main = datetime.now().strftime('%Y%m%d_%H%M%S')
            results_dir = (
                Path(__file__).resolve().parents[1]
                / "result"
                / house_maker
                / f"{house_number}号地"
                / target_name
                / "nmax_exploration"
                / f"Nmax{nmax}"
                / timestamp_main
            )
            results_dir.mkdir(parents=True, exist_ok=True)
        
        nmax_seed_results = {}
        
        # 8シード実行
        for seed in range(NUM_SEEDS):
            print(f"  Seed {seed:02d}/{NUM_SEEDS-1:02d}: ", end="", flush=True)
            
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
                    n_active_states = len(state_summary[state_summary['state'] != 0])
                    nmax_seed_results[seed] = n_active_states
                    print(f"✓ {n_active_states} states", flush=True)
                else:
                    print(f"⚠️ No result", flush=True)
            
            except Exception as e:
                print(f"❌ Error: {str(e)}", flush=True)
                import traceback
                traceback.print_exc()
        
        # Nmax完了サマリー
        if nmax_seed_results:
            n_states_list = list(nmax_seed_results.values())
            mean_states = np.mean(n_states_list)
            std_states = np.std(n_states_list)
            print(f"\n  ✅ Nmax={nmax} 完了")
            print(f"     活動状態数: 平均={mean_states:.1f} ± {std_states:.1f}")
            print(f"     範囲: {min(n_states_list)}～{max(n_states_list)} states")
            print(f"     結果ディレクトリ: {results_dir}\n")
            
            house_nmax_results[nmax] = nmax_seed_results
        else:
            print(f"\n  ⚠️ Nmax={nmax} で結果が生成されませんでした\n")
    
        all_nmax_results[house_number] = house_nmax_results

    print(f"\n{'='*80}")
    print(f"✅ 【{target_name}】すべてのNmaxでの実行が完了しました")
    print(f"{'='*80}\n")

    # ===============================
    # サマリーテーブルを表示
    # ===============================
    print(f"\n📊 【{target_name}】結果サマリー表\n")

    for house_num in TARGET_HOUSES:
        if house_num not in all_nmax_results or not all_nmax_results[house_num]:
            continue
        
        print(f"\n【{house_num}号地】")
        print(f"{'─'*85}")
        print(f"Nmax  | Seed 0～7 での活動状態数                              | 平均    | 標準偏差")
        print(f"──────┼──────────────────────────────────────────────────────┼─────────┼──────────")
        
        for nmax in NMAX_VALUES:
            if nmax in all_nmax_results[house_num]:
                results = all_nmax_results[house_num][nmax]
                n_states = [results.get(seed, "?") for seed in range(NUM_SEEDS)]
                states_str = ', '.join([str(n) for n in n_states])
                
                valid_states = [n for n in n_states if isinstance(n, int)]
                if valid_states:
                    mean_n = np.mean(valid_states)
                    std_n = np.std(valid_states)
                    print(f"{nmax:4d}  | {states_str:50s} | {mean_n:7.1f} | {std_n:8.2f}")
                else:
                    print(f"{nmax:4d}  | {states_str:50s} | {'N/A':>7s} | {'N/A':>8s}")

    print(f"\n{'='*85}\n")
print(f"   5. 結果を先生に報告")
print(f"{'='*85}\n")
