# vLLM 高并发推理服务 Benchmark

基于 vLLM 0.4.x 部署 Qwen2.5-7B-Instruct，覆盖 Tensor Parallel 对比、量化方案对比、
高并发压测三个维度，附完整踩坑记录。

## 目录结构

```
vllm-benchmark/
├── scripts/
│   ├── start_vllm.sh         # vLLM 启动脚本（支持 5 种配置）
│   ├── benchmark.py          # 异步并发压测脚本（streaming 模式，测 TTFT/TPOT）
│   ├── run_tp_experiment.sh  # TP 对比实验一键脚本
│   ├── plot_results.py       # 结果可视化（吞吐/延迟/TTFT 对比图）
│   └── gen_mock_results.py   # Mock 数据生成器（无 GPU 时验证图表）
├── results/                  # benchmark JSON 结果（自动生成）
├── docs/
│   └── pitfalls.md          # 踩坑记录（可直接发布到知乎）
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
pip install vllm>=0.4.0 aiohttp matplotlib numpy
```

### 2. 启动 vLLM server

```bash
# 基础配置（fp16, tp=1）
bash scripts/start_vllm.sh baseline

# AWQ int4 量化
AWQ_MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ bash scripts/start_vllm.sh int4
```

### 3. 跑压测

```bash
# 压测不同并发等级
python scripts/benchmark.py \
  --base-url http://localhost:8000 \
  --concurrency 1 4 8 16 32 \
  --requests-per-level 100 \
  --output results/bench_baseline.json \
  --tag tp1_fp16
```

### 4. 对比实验（需要多张 GPU）

```bash
# 自动依次跑 TP=1/2/4，生成对比图
bash scripts/run_tp_experiment.sh
```

### 5. 生成图表

```bash
python scripts/plot_results.py --results-dir results/
```

### 无 GPU 时本地验证

```bash
python scripts/gen_mock_results.py   # 生成 mock 数据
python scripts/plot_results.py       # 验证图表逻辑
```

## 核心指标说明

| 指标 | 含义 | 影响 |
|------|------|------|
| TTFT | Time To First Token，首 token 延迟 | 流式响应的"反应速度" |
| TPOT | Time Per Output Token，每 token 耗时 | 打字机速度 |
| 吞吐量 (req/s) | 单位时间请求数 | 服务容量 |
| P99 延迟 | 99% 请求的端到端延迟 | 长尾用户体验 |

## 实验矩阵

| 实验维度 | 配置 |
|---------|------|
| Tensor Parallel | TP=1 / TP=2 / TP=4 |
| 量化 | fp16 / int8 (bitsandbytes) / int4 (AWQ) |
| 并发度 | 1 / 2 / 4 / 8 / 16 / 32 |

## 关键结论（详见 docs/pitfalls.md）

- **chunked-prefill 是混合长短 prompt 场景的必选项**，可将 TTFT P99 从 P50 的 8x 降到 3x
- **AWQ int4 吞吐提升 45%，而 int8 (bnb) 几乎没有吞吐收益**
- **TP 并非越大越好**：低并发下 TP=4 的 all-reduce 通信开销会增加延迟
- **`max-model-len` 是调优 KV cache 的最直接手段**

## 踩坑文章

详细踩坑记录见 [docs/pitfalls.md](docs/pitfalls.md)，
包含 7 个真实问题、根因分析和解决方案，可直接发布为知乎文章。
