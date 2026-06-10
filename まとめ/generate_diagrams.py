#!/usr/bin/env python3
"""
Mermaid図をSVGに変換（Pythonベース、外部依存なし）
graphviz風のテキスト図も出力
"""

import os
from pathlib import Path

output_dir = Path("/home/ioroi/H")

# テキストベースのASCII図
ascii_diagram = """
┌─────────────────────────────────────────────────────────────────────────┐
│                     HDP-HSMM Nmax探索フロー                              │
└─────────────────────────────────────────────────────────────────────────┘

【入力】 17,520レコード（生データ）
   ↓
【前処理】0値除外 (93.9%) → 1,060レコード
   ↓
   ├─ Log1p変換
   ├─ StandardScaler正規化
   └─ mask_nonzero生成
   ↓
【条件・パラメータ】
   ├─ Nmax ∈ {8, 10, 12, 15, 20}
   ├─ γ=4.0, α=2.0, κ₀=0.03（固定）
   ├─ 8シード実行
   └─ PoissonDuration(α₀=10, β₀=2)
   ↓
【HDP-HSMM学習】(各Nmax×シード)
   ├─ Weak-Limit HDPHSMM初期化
   ├─ モデルにデータ追加
   ├─ Gibbs Sampling (50回、早期終了あり)
   └─ stateseq出力 (1,060個)
   ↓
【潜在変数】
   ├─ 隠れ状態 zₜ ∈ {0,1,...,Nmax}
   ├─ 状態継続時間 dₛ ~ Poisson
   └─ 状態遷移確率 Tₛ→ₛ'
   ↓
【復元処理】全時系列に復元
   └─ stateseq_full[17,520]（State 0 = ゼロ期間）
   ↓
【出力ファイル】
   ├─ state_summary.csv（状態メトリクス）
   │  └─ state, n_points, avg_duration_min, mean_消費量
   └─ state_sequence.csv（時系列）
      └─ datetime, state, hour, day_of_week
   ↓
【分析】
   ├─ 出現頻度計算（≥6/8シード = 安定）
   ├─ Nmax vs 安定状態数プロット
   ├─ プラトー検出
   └─ 最適Nmax特定

┌─────────────────────────────────────────────────────────────────────────┐
│                             意図・目的                                   │
├─────────────────────────────────────────────────────────────────────────┤
│ ✓ 複数Nmax値での状態数を比較                                            │
│ ✓ プラトー検出で最適Nmax特定                                            │
│ ✓ 8シードで安定性検証                                                  │
│ ✓ 75%以上出現の状態を『意味のある状態』と判定                           │
└─────────────────────────────────────────────────────────────────────────┘
"""

# テキスト図を保存
text_path = output_dir / "hdphsmm_nmax_flowchart.txt"
with open(text_path, "w", encoding="utf-8") as f:
    f.write(ascii_diagram)
print(f"✅ ASCII図保存: {text_path}")

# GraphViz DOT形式も生成
dot_content = """digraph HDP_HSMM_Nmax {
    rankdir=TB;
    node [shape=box, style="rounded,filled", fillcolor="#E8F4F8", fontname="Arial"];
    
    # Input
    input [label="📥 入力\\n17,520レコード\\n(93.9%ゼロ)", fillcolor="#FFE8E8"];
    
    # Preprocessing
    preproc [label="⚙️ 前処理\\n0値除外→1,060\\nLog1p+Scaler"];
    
    # Conditions
    cond1 [label="Nmax∈{8,10,12,15,20}", shape="ellipse"];
    cond2 [label="γ=4.0, α=2.0, κ₀=0.03", shape="ellipse"];
    seeds [label="8シード実行", shape="ellipse"];
    
    # Learning
    learn [label="🧠 HDP-HSMM学習\\nGibbs Sampling (50iter)", fillcolor="#E8F8E8"];
    
    # Latent
    latent [label="🎯 潜在変数\\nzₜ, dₛ, Transition", shape="diamond"];
    
    # Restoration
    restore [label="🔄 復元\\nstateseq_full (17,520)", fillcolor="#F0E8F8"];
    
    # Output
    output1 [label="📊 state_summary.csv", fillcolor="#F0F8E8"];
    output2 [label="📊 state_sequence.csv", fillcolor="#F0F8E8"];
    
    # Analysis
    analysis [label="💡 分析\\nNmax vs 安定状態数", fillcolor="#FFF8E8"];
    
    # Edges
    input -> preproc;
    preproc -> learn;
    cond1 -> learn;
    cond2 -> learn;
    seeds -> learn;
    learn -> latent;
    latent -> restore;
    restore -> output1;
    restore -> output2;
    output1 -> analysis;
    output2 -> analysis;
}
"""

dot_path = output_dir / "hdphsmm_nmax_flowchart.dot"
with open(dot_path, "w", encoding="utf-8") as f:
    f.write(dot_content)
print(f"✅ GraphViz DOT保存: {dot_path}")

print(f"\n📝 次のステップ:")
print(f"   1️⃣ HTML版を使用 (推奨):")
print(f"      file:///home/ioroi/H/hdphsmm_nmax_flowchart.html")
print(f"\n   2️⃣ または graphviz をインストール:")
print(f"      sudo apt install graphviz")
print(f"      dot -Tpng {dot_path} -o {output_dir}/hdphsmm_nmax_flowchart.png")
print(f"\n   3️⃣ または mermaid.live でオンライン変換:")
print(f"      https://mermaid.live")
print(f"      → {output_dir}/hdphsmm_nmax_flowchart.mmd をコピペ")
