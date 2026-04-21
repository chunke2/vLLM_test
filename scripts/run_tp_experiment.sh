#!/usr/bin/env bash
# =============================================================
#  TP 对比实验一键脚本
#  依次启动不同 tensor-parallel-size，跑 benchmark，收集结果
#
#  使用场景：你有 4 张 A100/H100
#  用法：bash scripts/run_tp_experiment.sh
# =============================================================

set -euo pipefail

BENCH_SCRIPT="scripts/benchmark.py"
START_SCRIPT="scripts/start_vllm.sh"
PORT=8000
RESULTS_DIR="results"
mkdir -p "$RESULTS_DIR"

# 等待 vLLM server 就绪
wait_for_server() {
  local max_wait=120
  local waited=0
  echo -n "等待 server 启动"
  while ! curl -s "http://localhost:${PORT}/health" > /dev/null 2>&1; do
    sleep 2
    waited=$((waited + 2))
    echo -n "."
    if [[ $waited -ge $max_wait ]]; then
      echo " 超时！"
      return 1
    fi
  done
  echo " 就绪 (${waited}s)"
}

kill_server() {
  echo "关闭 server..."
  pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
  sleep 3
}

# ── 实验矩阵 ──────────────────────────────────────────────
declare -a CONFIGS=("baseline" "tp2" "tp4")
declare -a TAGS=("tp1_fp16" "tp2_fp16" "tp4_fp16")

for i in "${!CONFIGS[@]}"; do
  CONFIG="${CONFIGS[$i]}"
  TAG="${TAGS[$i]}"
  OUTPUT="${RESULTS_DIR}/bench_${TAG}.json"

  echo ""
  echo "============================================"
  echo " 实验: $TAG"
  echo "============================================"

  # 1. 启动 vLLM
  bash "$START_SCRIPT" "$CONFIG" &
  SERVER_PID=$!

  # 2. 等待就绪
  if ! wait_for_server; then
    echo "Server 启动失败，跳过 $CONFIG"
    kill_server
    continue
  fi

  # 3. 跑 benchmark（分三个并发级别）
  python "$BENCH_SCRIPT" \
    --base-url "http://localhost:${PORT}" \
    --concurrency 1 4 8 16 32 \
    --requests-per-level 100 \
    --output "$OUTPUT" \
    --tag "$TAG"

  # 4. 关闭 server
  kill_server
  wait $SERVER_PID 2>/dev/null || true

  echo "结果保存至: $OUTPUT"
done

echo ""
echo "所有实验完成，开始生成对比图表..."
python scripts/plot_results.py --results-dir "$RESULTS_DIR"
