#!/usr/bin/env bash
# =============================================================
#  vLLM 启动脚本集合
#  用法：
#    bash scripts/start_vllm.sh baseline      # fp16, tp=1
#    bash scripts/start_vllm.sh tp2           # fp16, tp=2
#    bash scripts/start_vllm.sh tp4           # fp16, tp=4
#    bash scripts/start_vllm.sh int8          # int8 量化, tp=1
#    bash scripts/start_vllm.sh int4          # int4(AWQ), tp=1
# =============================================================

set -euo pipefail

MODEL=${MODEL:-"Qwen/Qwen2.5-7B-Instruct"}
PORT=8000
LOG_DIR="results/logs"
mkdir -p "$LOG_DIR"

CONFIG=${1:-"baseline"}

# ── 踩坑记录 #1：gpu-memory-utilization 设太高会 OOM ──────
# Qwen2.5-7B fp16 在 A100-40G 上约占 14GB，设 0.90 比较安全。
# 如果 OOM，先降到 0.85，再降 max-model-len。
GPU_MEM_UTIL=0.90

# ── 踩坑记录 #2：max-model-len 和 KV cache 的关系 ──────────
# KV cache 大小 ∝ max-model-len × num_layers × head_dim × 2(K+V)
# 调小这个值是解决 OOM 的最直接手段之一
MAX_MODEL_LEN=4096

echo "=========================================="
echo " 启动配置: $CONFIG"
echo " 模型: $MODEL"
echo " GPU 显存利用率: $GPU_MEM_UTIL"
echo "=========================================="

case "$CONFIG" in

  baseline)
    # fp16, 单卡，最基础配置
    python -m vllm.entrypoints.openai.api_server \
      --model "$MODEL" \
      --dtype float16 \
      --tensor-parallel-size 1 \
      --gpu-memory-utilization "$GPU_MEM_UTIL" \
      --max-model-len "$MAX_MODEL_LEN" \
      --port "$PORT" \
      --served-model-name "default" \
      --enable-chunked-prefill \       # 踩坑记录 #3：开 chunked-prefill 显著降低长 prompt 下的 TTFT 抖动
      --trust-remote-code \
      2>&1 | tee "$LOG_DIR/vllm_${CONFIG}.log"
    ;;

  tp2)
    # tensor parallel = 2，需要 2 张 GPU
    CUDA_VISIBLE_DEVICES=0,1 python -m vllm.entrypoints.openai.api_server \
      --model "$MODEL" \
      --dtype float16 \
      --tensor-parallel-size 2 \
      --gpu-memory-utilization "$GPU_MEM_UTIL" \
      --max-model-len "$MAX_MODEL_LEN" \
      --port "$PORT" \
      --served-model-name "default" \
      --enable-chunked-prefill \
      --trust-remote-code \
      2>&1 | tee "$LOG_DIR/vllm_${CONFIG}.log"
    ;;

  tp4)
    # tensor parallel = 4，需要 4 张 GPU
    # 踩坑记录 #4：TP 增大后，all-reduce 通信开销上升，
    # 小 batch 场景下 TP=4 不一定比 TP=2 快
    CUDA_VISIBLE_DEVICES=0,1,2,3 python -m vllm.entrypoints.openai.api_server \
      --model "$MODEL" \
      --dtype float16 \
      --tensor-parallel-size 4 \
      --gpu-memory-utilization "$GPU_MEM_UTIL" \
      --max-model-len "$MAX_MODEL_LEN" \
      --port "$PORT" \
      --served-model-name "default" \
      --enable-chunked-prefill \
      --trust-remote-code \
      2>&1 | tee "$LOG_DIR/vllm_${CONFIG}.log"
    ;;

  int8)
    # bitsandbytes int8 量化（不需要预转换模型）
    # 踩坑记录 #5：bitsandbytes int8 在 vLLM 中首次 load 极慢（10min+），
    # 建议用 --load-format bitsandbytes 并提前下载好权重
    python -m vllm.entrypoints.openai.api_server \
      --model "$MODEL" \
      --dtype float16 \
      --quantization bitsandbytes \
      --load-format bitsandbytes \
      --tensor-parallel-size 1 \
      --gpu-memory-utilization "$GPU_MEM_UTIL" \
      --max-model-len "$MAX_MODEL_LEN" \
      --port "$PORT" \
      --served-model-name "default" \
      --trust-remote-code \
      2>&1 | tee "$LOG_DIR/vllm_${CONFIG}.log"
    ;;

  int4)
    # AWQ int4 量化，需要使用已量化的 AWQ 模型
    # 推荐：Qwen/Qwen2.5-7B-Instruct-AWQ
    AWQ_MODEL="${AWQ_MODEL:-Qwen/Qwen2.5-7B-Instruct-AWQ}"
    echo "使用 AWQ 模型: $AWQ_MODEL"
    python -m vllm.entrypoints.openai.api_server \
      --model "$AWQ_MODEL" \
      --dtype float16 \
      --quantization awq \
      --tensor-parallel-size 1 \
      --gpu-memory-utilization "$GPU_MEM_UTIL" \
      --max-model-len "$MAX_MODEL_LEN" \
      --port "$PORT" \
      --served-model-name "default" \
      --trust-remote-code \
      2>&1 | tee "$LOG_DIR/vllm_${CONFIG}.log"
    ;;

  *)
    echo "未知配置: $CONFIG"
    echo "可用: baseline | tp2 | tp4 | int8 | int4"
    exit 1
    ;;
esac
