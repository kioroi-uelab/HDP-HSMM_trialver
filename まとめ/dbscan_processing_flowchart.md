# HDP-HSMM → DBSCAN 処理フロー

> **スクリプト対応**
> - HDP-HSMM学習: `maruyama_hsmm/hdphsmm_nmax_multi_resume.py`
> - DBSCAN以降: `state_matching_dbscan.ipynb`
> - 接続点: `hsmm_state_summary_XX.csv` / `hsmm_state_sequence_XX.csv`（8シード分）

```mermaid
flowchart TD
    A([開始]) --> B[CSVファイル読み込み\n30分間隔 2024年度データ]

    subgraph PREPROC["前処理 make_preprocessed_data()"]
        B --> C{0値除外\nEXCLUDE_ZERO=True}
        C -- "消費量 > 0.1 のみ抽出" --> D[log1p 変換\n+ StandardScaler 正規化]
        C -- "ゼロ値" --> Z0[state=0 として保持\n時系列に後で復元]
    end

    D --> E

    subgraph HSMM["HDP-HSMM学習 run_single_experiment()\n× 8 seeds × Nmax=20"]
        E[WeakLimitHDPHSMM モデル構築\n観測分布: Gaussian\n継続時間分布: Poisson] --> F[ギブスサンプリング\n最大50イテレーション]
        F --> G{早期終了判定\n相対変化 < 2.5e-3\n4回連続?}
        G -- No --> F
        G -- Yes --> H[学習完了]
        H --> I[状態列 stateseq 取得\n0値を state=0 で復元]
        I --> J[各状態の統計量集計\n継続時間・平均消費量\nセグメント数]
        J --> K[hsmm_state_summary_XX.csv 保存\nhsmm_state_sequence_XX.csv 保存]
    end

    K --> L["8シード分の\nhsmm_state_summary × hsmm_state_sequence\n蓄積完了"]

    subgraph DBSCAN_PREP["特徴量準備 create_state_correspondence_table()"]
        L --> M[全シードのサマリをマージ\nstate=0 除外]
        M --> N[特徴量: 平均消費量・平均継続時間\nlog1p + StandardScaler]
    end

    subgraph DBSCAN_CLUSTER["DBSCANクラスタリング\neps=0.4, min_samples=3"]
        N --> O[DBSCAN.fit_predict]
        O --> P{クラスタ判定}
        P -- "cluster_id >= 0\nコア状態" --> Q[クラスタID付与]
        P -- "cluster_id = -1\nノイズ" --> R[ノイズ -1 としてマーク]
    end

    subgraph MAPPING["状態対応表の作成"]
        Q --> S["対応表 correspondence 生成\n{seed_id: {original_state to cluster_id}}"]
        R --> S
    end

    subgraph ENSEMBLE["アンサンブル時系列生成 apply_state_mapping()"]
        S --> T[各シードの時系列に\nクラスタIDをマッピング]
        T --> T2[state=0 → STANDBY_STATE_ID=-2\nDBSCANクラスタ0との混同を回避]
    end

    subgraph VOTING["多数決投票 ensemble_voting_with_smoothing()"]
        T2 --> U["タイムステップごとに\n8シードで多数決"]
        U --> V[最多票のクラスタIDを採用\nconfidence 算出]
        V --> W{確信度 < 0.5?}
        W -- "Yes: 前後が同じ状態\nなら置換" --> X[平滑化]
        W -- No --> Y[そのまま採用]
        X --> ZZ[smoothed_state 確定]
        Y --> ZZ
    end

    subgraph OUTPUT["出力"]
        ZZ --> AA[ensemble_states_XX号地_風呂_Nmax20.csv 保存\ncolumns: voted_state / smoothed_state / confidence]
        AA --> AB["ヒートマップ生成\n365日 × 48タイムステップ\n-2: 待機 灰 / -1: ノイズ 灰 / 0以上: 各クラスタ色"]
    end

    AB --> AC([完了])

    style PREPROC fill:#e8f4f8,stroke:#5ba3c9
    style HSMM fill:#fef9e7,stroke:#f0c040
    style DBSCAN_PREP fill:#f0fff0,stroke:#5cb85c
    style DBSCAN_CLUSTER fill:#f0fff0,stroke:#5cb85c
    style MAPPING fill:#f0fff0,stroke:#5cb85c
    style ENSEMBLE fill:#fdf2f8,stroke:#c0579a
    style VOTING fill:#fdf2f8,stroke:#c0579a
    style OUTPUT fill:#f5f5f5,stroke:#999
```
