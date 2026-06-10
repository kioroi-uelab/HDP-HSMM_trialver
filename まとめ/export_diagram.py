#!/usr/bin/env python3
"""
HDP-HSMM Nmax探索のフロー図をMermaid形式で出力
"""

mermaid_content = """graph TB
    subgraph Input["📥 入力データ"]
        RawData["🌡️ 生データ<br/>17,520レコード<br/>30分間隔<br/>2024年度"]
        RawDesc["列: 日時, 湯消費量(風呂)<br/>特性: 93.9%がゼロ"]
    end
    
    subgraph Preprocessing["⚙️ 前処理"]
        Exclude["🔴 0値除外<br/>threshold = 0.1L"]
        TrainData["訓練データ抽出<br/>n = 1,060個"]
        Log1p["Log1p変換<br/>y = log(1 + x)"]
        Scale["StandardScaler正規化<br/>Z = (Y - μ) / σ"]
        PreOutput["出力:<br/>data_scaled: (1060, 1)<br/>mask_nonzero: (17520,)"]
    end
    
    subgraph Conditions["📋 条件・パラメータ"]
        Nmax["Nmax ∈ {8,10,12,15,20}<br/>最大状態数上限"]
        Fixed["固定パラメータ:<br/>γ=4.0, α=2.0<br/>κ₀=0.03"]
        Seeds["8シード実行<br/>重複を避ける独立初期化"]
        PoissonDur["Duration分布:<br/>PoissonDuration<br/>α₀=10, β₀=2"]
    end
    
    subgraph Learning["🧠 HDP-HSMM学習"]
        Init["モデル初期化<br/>Weak-Limit HDPHSMM"]
        AddData["データ追加<br/>model.add_data<br/>(data_scaled)"]
        Gibbs["Gibbs Sampling<br/>50回反復<br/>早期終了 (patience=4)"]
        StateSeq["出力:<br/>stateseq: (1060,)<br/>state番号の系列"]
    end
    
    subgraph LatentVars["🎯 潜在変数"]
        HiddenStates["隠れ状態 zₜ ∈ {0,1,...,Nmax}<br/>✓ 消費パターンを表現<br/>✓ 遷移確率で系列構造を捉える"]
        StateDuration["状態継続時間 dₛ<br/>✓ 各消費パターンの持続期間<br/>✓ Poisson分布で生成"]
        Transition["状態遷移確率<br/>✓ 状態から状態への遷移<br/>✓ HDP-HSMMがデータから学習"]
    end
    
    subgraph Restoration["🔄 復元処理"]
        Restore["全時系列への復元<br/>stateseq_full = zeros(17520)<br/>stateseq_full[mask_nonzero]<br/>= stateseq"]
        RestoreOut["出力:<br/>stateseq_full: (17520,)<br/>State 0 = ゼロ値期間<br/>State 1+ = 推定状態"]
    end
    
    subgraph OutputVars["📊 出力変数"]
        StateSummary["state_summary CSV<br/>✓ state番号<br/>✓ 出現データ数<br/>✓ 平均消費量[L]<br/>✓ 平均持続時間[分]<br/>✓ セグメント数"]
        StateSeq["state_sequence CSV<br/>✓ 日時<br/>✓ 推定state<br/>✓ 曜日・時刻"]
    end
    
    subgraph Intent["💡 意図・目的"]
        Purpose["✓ 複数Nmax値での状態数を比較<br/>✓ プラトー検出で最適Nmax特定<br/>✓ 8シードで安定性検証<br/>✓ 75%以上出現の状態を<br/>　『意味のある状態』と判定"]
    end
    
    RawData --> Exclude
    RawDesc --> Exclude
    Exclude --> TrainData
    TrainData --> Log1p
    Log1p --> Scale
    Scale --> PreOutput
    
    Nmax --> Init
    Fixed --> Init
    Seeds --> Gibbs
    PoissonDur --> Init
    
    PreOutput --> AddData
    AddData --> Init
    Init --> Gibbs
    Gibbs --> StateSeq
    
    StateSeq --> HiddenStates
    StateSeq --> StateDuration
    StateSeq --> Transition
    
    StateSeq --> Restore
    PreOutput --> Restore
    Restore --> RestoreOut
    
    RestoreOut --> StateSummary
    RestoreOut --> StateSeq
    
    StateSummary --> Purpose
    StateSeq --> Purpose
"""

# Markdown形式でも保存
markdown_content = """# HDP-HSMM Nmax探索フロー図

## 学習の概要

HDP-HSMM（Hierarchical Dirichlet Process Hidden Semi-Markov Model）を使用して、
複数のNmax値での消費パターン抽出を行い、最適なNmaxを特定します。

## 処理フロー

```mermaid
""" + mermaid_content + """
```
"""

# ファイル出力
output_dir = "/home/ioroi/H"

# Mermaidファイル
with open(f"{output_dir}/hdphsmm_nmax_flowchart.mmd", "w", encoding="utf-8") as f:
    f.write(mermaid_content)
print(f"✅ Mermaidファイル保存: {output_dir}/hdphsmm_nmax_flowchart.mmd")

# Markdownファイル
with open(f"{output_dir}/hdphsmm_nmax_flowchart.md", "w", encoding="utf-8") as f:
    f.write(markdown_content)
print(f"✅ Markdownファイル保存: {output_dir}/hdphsmm_nmax_flowchart.md")

print("\n📝 次のステップ:")
print("   1. npm install -g mermaid-cli")
print(f"   2. mmdc -i {output_dir}/hdphsmm_nmax_flowchart.mmd -o {output_dir}/hdphsmm_nmax_flowchart.png")
print("   または")
print(f"   2. mmdc -i {output_dir}/hdphsmm_nmax_flowchart.mmd -o {output_dir}/hdphsmm_nmax_flowchart.svg")
