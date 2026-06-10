#!/usr/bin/env python3
"""
Mermaid記法をPNGに変換（オンラインAPI + ブラウザレンダリング）
"""

import base64
import requests
from pathlib import Path

# Mermaid記法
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

output_dir = Path("/home/ioroi/H")

try:
    # Mermaid.ink APIを使用
    mermaid_b64 = base64.b64encode(mermaid_content.encode()).decode()
    api_url = f"https://mermaid.ink/img/{mermaid_b64}"
    
    print(f"🔄 mermaid.ink APIからPNG取得中...")
    response = requests.get(api_url, timeout=10)
    
    if response.status_code == 200:
        png_path = output_dir / "hdphsmm_nmax_flowchart.png"
        with open(png_path, "wb") as f:
            f.write(response.content)
        print(f"✅ PNG保存: {png_path}")
    else:
        print(f"⚠️ API エラー: {response.status_code}")
        print("   手動で以下にアクセス:")
        print(f"   https://mermaid.live")
        
except Exception as e:
    print(f"❌ エラー: {e}")
    print("\n代替案:")
    print("1. オンラインツール: https://mermaid.live でMermaidコードをペースト")
    print("2. または GitHubで .md ファイルを表示（自動レンダリング）")

# HTML版も生成（ブラウザで表示可能）
html_content = f"""<!DOCTYPE html>
<html lang="ja">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>HDP-HSMM Nmax探索フロー図</title>
    <script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 20px;
            background: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            border-bottom: 3px solid #0066cc;
            padding-bottom: 10px;
        }}
        .mermaid {{
            display: flex;
            justify-content: center;
            background: #fafafa;
            padding: 20px;
            border-radius: 6px;
            overflow-x: auto;
        }}
        .info {{
            background: #e3f2fd;
            border-left: 4px solid #2196F3;
            padding: 15px;
            margin: 20px 0;
            border-radius: 4px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🔬 HDP-HSMM Nmax探索 - 処理フロー図</h1>
        
        <div class="info">
            <strong>📋 説明:</strong> このフロー図は、複数のNmax値を使用してHDP-HSMMで
            消費パターンを抽出し、最適なNmaxを特定するプロセスを示しています。
        </div>
        
        <div class="mermaid">
{mermaid_content}
        </div>
        
        <div class="info">
            <strong>💡 主要な特徴:</strong><br>
            ✓ 複数Nmax値 (8, 10, 12, 15, 20) での並列実行<br>
            ✓ 8シード実行で安定性を検証<br>
            ✓ 0値除外で統計的意味を確保<br>
            ✓ プラトー検出で最適Nmaxを特定
        </div>
    </div>
</body>
</html>
"""

html_path = output_dir / "hdphsmm_nmax_flowchart.html"
with open(html_path, "w", encoding="utf-8") as f:
    f.write(html_content)
print(f"✅ HTML保存: {html_path}")
print(f"   ブラウザで開いてください: file://{html_path}")
