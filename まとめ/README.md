# HDP-HSMM & DBSCAN 時系列解析パイプライン 概要

本ドキュメントは、水光熱データ（温水・ガス消費量等）から潜在的な消費パターン（状態）を抽出し、複数シード間のばらつきを排除して安定した統合時系列データを構築する一連の解析処理プロセスについてまとめたものです。

解析パイプラインは大きく分けて以下の2つのフェーズで構成されています。
1. **HDP-HSMM（階層的ディリクレ過程 隠れセミマルコフモデル）による個別シードのパターン学習**
2. **DBSCAN クラスタリングと多数決（アンサンブル）による代表状態の抽出・時系列復元および可視化**

---

## 🛠️ パイプライン全体フロー

```mermaid
flowchart TD
    A([開始：30分間隔 2024年度データ]) --> B["1. HDP-HSMM学習 (hdphsmm_nmax_multi_resume.py)"]
    B --> B1["前処理: 0値除外・対数変換 (log1p)・標準化"]
    B1 --> B2["WeakLimitHDPHSMM学習 (50 iters, 8 seeds, Nmax=20)"]
    B2 --> B3["全時系列への復元 (0値をState 0として復元)"]
    B3 --> C["中間出力 (hsmm_state_summary_XX.csv / hsmm_state_sequence_XX.csv)"]
    
    C --> D["2. 統合・可視化 (state_matching_dbscan.ipynb)"]
    D --> D1["特徴量抽出: 各シードの平均消費量・平均継続時間 (log1p + 標準化)"]
    D1 --> D2["2D DBSCANクラスタリング (eps=0.4, min_samples=4)"]
    D2 --> D3["状態対応表作成 (各シードの状態IDをDBSCANクラスタIDへマッピング)"]
    D3 --> D4["多数決投票 (8シード間で最頻状態を採用) & 確信度評価"]
    D4 --> D5["時間平滑化 (確信度 < 0.5 の境界ノイズを除去)"]
    
    D5 --> E["最終出力 (アンサンブルCSV、コア状態一覧、カレンダーヒートマップ)"]
    E --> F([完了])
```

詳細な個別フローチャートについては、以下を参照してください。
- HDP-HSMM学習フェーズ: [hdphsmm_nmax_flowchart.md](file:///home/ioroi/H/HDP-HSMM_trialver/%E3%81%BE%E3%81%A8%E3%82%81/hdphsmm_nmax_flowchart.md)
- DBSCAN・投票フェーズ: [dbscan_processing_flowchart.md](file:///home/ioroi/H/HDP-HSMM_trialver/%E3%81%BE%E3%81%A8%E3%82%81/dbscan_processing_flowchart.md)

---

## 1. HDP-HSMM 最適化探索
実行スクリプト: [hdphsmm_nmax_multi_resume.py](file:///home/ioroi/H/HDP-HSMM_trialver/maruyama_hsmm/hdphsmm_nmax_multi_resume.py)

### 📥 入力データ
- **生データ CSV ファイル**:
  - パス: `/mnt/d/マイドライブ/01_研究/02_円山町/1_データ前処理/12_一括処理後データ/大林新星和不動産/{号地}号地/{号地}_30Min.csv`
  - データ期間: 2024年度（`2024-04-01 00:00:00` ～ `2025-03-31 23:30:00`）
  - データ間隔: 30分（年間 17,520 レコード）
  - 列構成: `日時` 列、および自動検出された数値型の消費量データ列（例: `湯消費量（風呂）`, `湯消費量（水栓・シャワー）`）

### ⚙️ 主な処理内容
1. **分析対象列の自動抽出**:
   [detect_analysis_targets_from_csv](file:///home/ioroi/H/HDP-HSMM_trialver/maruyama_hsmm/hdphsmm_nmax_multi_resume.py#L84) により、除外キーワード（'日時', 'Temp', 'ガス消費量（燃料電池＋熱源機）', '熱量(床暖房・追い炊き)'）を含まない数値列を自動検出します。
2. **前処理 ([make_preprocessed_data](file:///home/ioroi/H/HDP-HSMM_trialver/maruyama_hsmm/hdphsmm_nmax_multi_resume.py#L164))**:
   - **ゼロ値除外 (`EXCLUDE_ZERO=True`)**: 消費量が 0.1 L 以下のデータを訓練データから一時的に除外します（お風呂等の未使用時間帯が約90%以上を占め、学習の妨げになるのを防ぐため）。
   - **対数変換と正規化**: 残った非ゼロデータに対し、`log1p` 変換（`y = log(1 + x)`）を施したのち、`StandardScaler` により平均0、標準偏差1に標準化します。
3. **Weak-Limit HDP-HSMM の学習 ([run_single_experiment](file:///home/ioroi/H/HDP-HSMM_trialver/maruyama_hsmm/hdphsmm_nmax_multi_resume.py#L190))**:
   - `pyhsmm` を使用し、最大潜在状態数上限 $N_{max}=20$ でモデルを構築。
   - 観測モデルには **多次元ガウス分布（Gaussian）**、継続時間（Duration）モデルには **ポアソン分布（PoissonDuration）** を使用。
   - ギブスサンプリングを最大50イテレーション実行。相対尤度の変化量が `2.5e-3` 未満の状態が4回連続した場合に早期終了（Early Stopping）を行います。
   - 異なる乱数シード（Seed 00～07の計8回）で並列かつ独立に学習を実行し、局所解へのトラップを評価します。
4. **時系列と統計量の復元**:
   - 学習した状態系列を元の 17,520 レコード of timeline へ復元。その際、前処理で除外されたゼロ値データに対しては固定で **State 0（待機状態）** を割り当てます。
   - 復元されたタイムライン上で、状態ごとの出現データ数、連続セグメント数、平均継続時間（分）、および元のスケールに逆変換した平均消費量（L）を算出します。

### 📤 出力データ
結果は以下のディレクトリ構成で保存されます。
`HDP-HSMM_trialver/result/大林新星和不動産/{号地}号地/{ターゲット名}/nmax_exploration/Nmax20/{YYYYMMDD_HHMMSS}/`

- **`hsmm_state_summary_{seed:02d}_{datetime}.csv`**:
  - **内容**: 状態ごとの統計サマリー
  - **主なカラム**: `state` (状態ID), `n_points` (サンプル数), `n_segments` (セグメント数), `avg_duration_min` (平均継続時間), `mean_湯消費量（...）` (元のスケールでの平均消費量)
- **`hsmm_state_sequence_{seed:02d}_{datetime}.csv`**:
  - **内容**: 17,520ステップ分の状態系列
  - **主なカラム**: `datetime`, `date`, `time`, `hour`, `minute`, `day_of_week`, `time_index` (0～17519), `state` (割り当てられた状態ID)

---

## 2. DBSCAN による状態統合とアンサンブル再構成
実行ノートブック: [state_matching_dbscan.ipynb](file:///home/ioroi/H/HDP-HSMM_trialver/state_matching_dbscan.ipynb)

### 📥 入力データ
- HDP-HSMMが出力した **8シード分** の `hsmm_state_summary_*.csv` および `hsmm_state_sequence_*.csv`

### ⚙️ 主な処理内容
1. **シード間状態のクラスタリングによるコア状態抽出 ([process_house_target](file:///home/ioroi/H/HDP-HSMM_trialver/state_matching_dbscan.ipynb#L774))**:
   - 8つのシードから、ゼロ値である State 0 を除いた全てのアクティブな状態の統計量（平均消費量および平均継続時間）をロードし、マージします。
   - 特徴量（平均消費量・平均継続時間）に対し、それぞれ `log1p` 変換と `StandardScaler` による標準化を施します（ハイブリッドスケール）。
   - **2D DBSCAN**（標準設定: `eps=0.4`, `min_samples=4`）を適用し、シード間で特性が類似している状態同士を同一のクラスタにグループ化します。
   - クラスタID $\ge 0$ となった状態を「コア状態（代表状態）」と定義し、ノイズと判定された状態には `-1` を付与します。
2. **状態対応表（Lookup Table）の作成 ([create_state_correspondence_table](file:///home/ioroi/H/HDP-HSMM_trialver/state_matching_dbscan.ipynb#L3990))**:
   - 各シード固有の状態ID（例: シード0のState 3, シード1のState 5）が、どのDBSCANクラスタID（例: クラスタ1）に対応するかを示すマッピング表を作成します。
3. **時系列マッピングの適用 ([apply_state_mapping](file:///home/ioroi/H/HDP-HSMM_trialver/state_matching_dbscan.ipynb#L4072))**:
   - 8シードそれぞれの元時系列（`state_sequence`）の状態IDを、対応表を用いてDBSCANクラスタID（$\ge 0$ またはノイズ `-1`）に変換します。
   - 元の State 0 (ゼロ値) については、DBSCANクラスタ0と混同するのを防ぐため、固定で **待機状態ID `STANDBY_STATE_ID = -2`** へマッピングします。
4. **アンサンブル多数決投票と時間平滑化 ([ensemble_voting_with_smoothing](file:///home/ioroi/H/HDP-HSMM_trialver/state_matching_dbscan.ipynb#L4108))**:
   - 17,520の各タイムステップにおいて、8つのマッピング済み時系列の間で多数決を行い、最も票数の多かったクラスタID（`voted_state`）を採用します。
   - 同時に、得票率を確信度（`confidence` = 多数派の票数 / 8）として算出します。
   - **境界ノイズの平滑化 (Smoothing)**: 多数決結果で `confidence` が 0.5 未満のタイムステップにおいて、前後（$t-1$ と $t+1$）の平滑化状態が一致していた場合、前後の状態に置き換えることで一時的なブレ（チャタリング）を除去します (`smoothed_state`)。
5. **月×時間帯ヒートマップの作成 ([create_all_heatmaps_batch](file:///home/ioroi/H/HDP-HSMM_trialver/state_matching_dbscan.ipynb#L5733))**:
   - 最終的な `smoothed_state` の1年間の分布を、365日 × 48時間枠（30分間隔）の2次元カレンダーヒートマップ（縦軸: 日付、横軸: 時間帯）として描画・保存します。
   - 各状態の代表的な「最頻状態ヒートマップ」と、状態が発生した割合を示す「出現頻度ヒートマップ」の2種類を生成します。

### 📤 出力データ
結果は以下のディレクトリ構成で保存されます。
`HDP-HSMM_trialver/result/大林新星和不動産/result/`

- **`dbscan_core_states/all_houses_dbscan_core_states.csv`**:
  - **内容**: 全住宅・全ターゲットから抽出されたDBSCANコア状態の要約一覧
  - **主なカラム**: `house_id`, `target`, `nmax`, `cluster_id` (代表状態ID), `出現シード数` (8シード中何シードに現れたか), `平均消費量_L`, `平均継続時間_分`, `年間発生回数`
- **`ensemble_timeseries/ensemble_states_{号地}号地_{ターゲット名}_Nmax20.csv`**:
  - **内容**: 多数決および平滑化を経た統合時系列データ
  - **主なカラム**: `time_index`, `voted_state`, `confidence`, `num_votes`, `seed_votes`, `smoothed_state`
- **`heatmaps/`**:
  - **`heatmap_state_{号地}号地_{ターゲット名}.png`**: 代表状態の年間カレンダー分布可視化（待機状態 `-2` やノイズ `-1` はグレー、コア状態は固有色で色分け）
  - **`heatmap_frequency_{号地}号地_{ターゲット名}.png`**: 各時間枠における発生頻度のヒートマップ

---

## ⚙️ 主要パラメータ設定値

| 解析フェーズ | パラメータ名 | 設定値 | 意味 |
| :--- | :--- | :--- | :--- |
| **HDP-HSMM** | `NMAX_VALUES` | `[20]` | 潜在状態数の上限値 |
| | `NUM_SEEDS` | `8` | 実行する初期化シード数（安定性検証用） |
| | `EXCLUDE_ZERO` | `True` | ゼロ値（閾値 0.1 L以下）を除外して学習を行うか |
| | `gamma` | `4.0` | 新しい状態が生成される度合いを調整する事前分布 |
| | `alpha` | `2.0` | 状態遷移の集中度合（値が大きいほど別状態へ遷移しやすい） |
| | `kappa_0` | `0.03` | 平均値の事前分布の広がりを調整するパラメータ |
| **DBSCAN** | `eps` | `0.4` | クラスタ判定 of 最大ユークリッド距離 |
| | `min_samples` | `4` | コア点と判定するために近傍に必要な最低データ（状態）数 |
| **Ensemble** | `STANDBY_STATE_ID`| `-2` | ゼロ値（State 0）をマッピングする固定待機ID |
| | `noise` | `-1` | DBSCANでどのクラスタにも属さなかったノイズ状態のID |

---

## 🚀 実行手順

### 1. HDP-HSMM学習の実行
スクリプトが存在するディレクトリに移動し、仮想環境のPythonインタープリタを使用して実行します。

```bash
cd /home/ioroi/H/HDP-HSMM_trialver/maruyama_hsmm
/home/ioroi/H/HDP-HSMM_trialver/hsmm_env/bin/python3 hdphsmm_nmax_multi_resume.py
```
※既に結果が存在するターゲットおよび住宅・Nmaxの組み合わせについては、自動的にスキップ（再開機能）されます。

### 2. DBSCANおよびアンサンブル投票・可視化の実行
Jupyter環境で [state_matching_dbscan.ipynb](file:///home/ioroi/H/HDP-HSMM_trialver/state_matching_dbscan.ipynb) を開きます。
1. 冒頭の「実行設定」セルにて、対象住宅リスト（`CALC_HOUSES`）、対象項目（`TARGET_NAMES` = `['風呂']` または `['水栓シャワー']` などの表記）を設定します。
2. ノートブックの全セルを順に実行（または `Run All`）します。
3. これにより、コア状態の抽出、時系列多数決マッピング、カレンダーヒートマップの生成がバッチで自動実行され、結果が `/home/ioroi/H/HDP-HSMM_trialver/result/大林新星和不動産/result/` 配下に保存されます。
