#!/bin/bash
# HDP-HSMM 100シードを FY2021〜FY2025・全48住宅についてローカルで順番に計算する。
# 実行: cd ~/H/HDP-HSMM_trialver/maruyama_hsmm && setsid nohup ./run_all_seed100.sh > run_all_seed100.log 2>&1 < /dev/null &
#
# - 計算済みの項目は自動でスキップされるので、途中で止まっても同じコマンドで再開できる。
# - 入力データは G: ドライブのマウント切れの影響を受けないよう、事前にローカルへコピーしたもの
#   （~/H/data/12_一括処理後データ）から読む。コピー方法:
#     sudo mount -t drvfs G: /mnt/d
#     rsync -rvh "/mnt/d/マイドライブ/01_研究/02_円山町/1_データ前処理/12_一括処理後データ/大林新星和不動産" ~/H/data/12_一括処理後データ/
#   元データを更新した場合は、同じ rsync を再実行してから計算すること。
# - メモリ不足でワーカーが落ちた項目は飛ばして先へ進むため、全年度を最大 MAX_PASSES 周して
#   取りこぼしを拾い直す（2周目以降は計算済み項目がスキップされるので短時間で終わる）。

set -u
cd "$(dirname "$0")"

PY=../hsmm_env/bin/python3
OUT=/home/ioroi/H/HDP-HSMM_trialver/result_seed100
DATA_ROOT="/home/ioroi/H/data/12_一括処理後データ"
HOUSES="80,81,82,83,84,85,92,93,94,95,96,97,98,99,100,115,116,117,118,119,120,121,122,123,124,125,126,127,148,149,150,152,153,154,155,156,157,158,159,160,169,170,171,172,173,174,175,176"
YEARS="2025 2024 2023 2022 2021"   # 優先度の高い2025・2024から
# 同時プロセス数。WSLのメモリ7.8GBでは15でOOM（強制終了）が出たため10にしている。
# .wslconfig でWSLのメモリを増やした場合は増やしてよい（目安: 1プロセス0.5GB）。
N_JOBS=10
MAX_PASSES=3

if [ ! -d "$DATA_ROOT/大林新星和不動産" ]; then
    echo "[$(date '+%F %T')] ❌ 入力データが見つかりません: $DATA_ROOT/大林新星和不動産"
    echo "   スクリプト冒頭のコメントの rsync でローカルにコピーしてから、再実行してください。"
    exit 1
fi

for PASS in $(seq 1 $MAX_PASSES); do
    echo "[$(date '+%F %T')] ######## ${PASS}周目 ########"
    for FY in $YEARS; do
        echo "[$(date '+%F %T')] ===== FY${FY} 開始 (${PASS}周目) ====="
        "$PY" hdphsmm_nmax_multi_resume.py \
            --fiscal-year "$FY" --num-seeds 100 --n-jobs "$N_JOBS" \
            --houses "$HOUSES" --result-root "$OUT" --data-root "$DATA_ROOT"
        RC=$?
        echo "[$(date '+%F %T')] ===== FY${FY} 終了 (${PASS}周目, exit=${RC}) ====="
    done
done
echo "[$(date '+%F %T')] 全年度終了"
