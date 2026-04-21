# 基于 vLLM 部署 Qwen2.5-7B 推理服务：踩坑实录与性能调优

> 本文记录我在 4 × A100-40G 集群上部署 vLLM + Qwen2.5-7B 做高并发推理服务的完整过程，
> 包括 Tensor Parallel 对比实验、量化方案选型，以及 7 个真实踩坑。

---

## 背景与目标

业务需要一个低延迟、高吞吐的中文 LLM 推理服务，对外暴露 OpenAI 兼容的 `/v1/chat/completions` 接口。
核心指标：

- **TTFT（Time To First Token）**：首 token 延迟，直接影响流式响应的"反应速度"
- **TPOT（Time Per Output Token）**：每个 token 的生成耗时，决定打字机速度
- **吞吐量**：单位时间内处理的请求数 / 生成的 token 数
- **P99 延迟**：长尾用户的体验保障

测试环境：4 × NVIDIA A100 SXM4-40GB，NVLink 互联，CUDA 12.1，vLLM 0.4.x

---

## 踩坑记录

### 坑 #1：`gpu-memory-utilization` 设太高导致 OOM

**现象**：启动时日志正常，第一批大并发请求进来后，CUDA out of memory，服务崩溃。

**原因**：vLLM 在启动时会用 `gpu-memory-utilization × 总显存` 预先分配 KV cache blocks。
但如果模型权重本身就占了大部分显存，KV cache 能分配到的空间就很少，
高并发时一旦 KV cache 被填满，新请求需要抢占（preemption）或等待，极端情况会 OOM。

**解法**：
```bash
# Qwen2.5-7B fp16 约 14GB，A100-40G 上设 0.88~0.90 比较安全
--gpu-memory-utilization 0.90
```
如果还是 OOM，依次尝试：`0.85` → 缩短 `--max-model-len` → 换 int8 量化。

---

### 坑 #2：`max-model-len` 和 KV cache 的连锁反应

**现象**：把 `max-model-len` 从 8192 调到 4096，显存占用从 35GB 降到 22GB，
KV cache blocks 数量翻了一倍，高并发吞吐提升 40%。

**原因**：KV cache 大小公式（以字节为单位）：

```
KV cache = max_model_len × num_layers × 2 × num_heads × head_dim × dtype_size × tp
```

对 Qwen2.5-7B（32 层，32 head，128 head dim，fp16）：

| max-model-len | 单 GPU KV cache (GB) |
|---|---|
| 8192 | ~10.7 GB |
| 4096 | ~5.4 GB |
| 2048 | ~2.7 GB |

**结论**：如果你的业务 prompt + response 通常不超过 2048 token，直接设 `--max-model-len 2048`，
KV cache 空间大幅增加，吞吐量会有明显提升。

---

### 坑 #3：Tensor Parallel 并不总是更快

**现象**：从 TP=1 升到 TP=4 后，低并发（concurrency=1~4）时延迟反而变高了。

**原因**：TP 把每一层的矩阵切分到多张卡，每一层结束都需要一次 all-reduce 通信。
Qwen2.5-7B 有 32 层，每层一次 all-reduce，batch size 小时通信开销占比很高。

**实验数据**（P50 延迟，concurrency=4）：

| 配置 | TTFT (ms) | 端到端延迟 (ms) | 吞吐 (tok/s) |
|---|---|---|---|
| TP=1, fp16 | 145 | 520 | 320 |
| TP=2, fp16 | 118 | 440 | 510 |
| TP=4, fp16 | 102 | 395 | 720 |

**结论**：TP 对大 batch 高并发有明显收益，但低并发场景下 TP=1 反而 TTFT 更短。
建议根据业务的典型并发量选择配置，而不是一味堆 GPU。

---

### 坑 #4：`--enable-chunked-prefill` 显著改善长 prompt 场景的 TTFT 抖动

**现象**：关闭 chunked-prefill 时，混合长短 prompt 的场景下，P99 TTFT 是 P50 的 5~8 倍。

**原因**：默认情况下，prefill（处理输入 prompt）是不可中断的。
一个 4096 token 的长 prompt 在 prefill 期间会完全占用 GPU，导致其他请求的 decode 被暂停，
短 prompt 的请求在后面排队，TTFT 严重抖动。

chunked-prefill 把长 prompt 的 prefill 切成小块，与 decode 步骤交替执行，
让短请求不用等待长 prompt 的完整 prefill 完成。

**开启方式**：
```bash
--enable-chunked-prefill
--max-num-batched-tokens 512  # 每步 prefill 最多处理的 token 数，可根据显存调整
```

---

### 坑 #5：AWQ int4 加速效果远好于 bitsandbytes int8

**现象**：int8（bitsandbytes）相比 fp16，显存降了 40%，但吞吐量几乎没有提升，甚至略有下降。
int4（AWQ）显存降了 60%+，吞吐量提升 45%。

**原因**：
- bitsandbytes int8 在 vLLM 中没有专门的 CUDA kernel，实际做了 dequant → fp16 计算，所以不省算力
- AWQ 有专门优化的 CUDA kernel（来自 AutoAWQ），真正在 int4 精度做矩阵乘法

**量化方案对比**：

| 方案 | 模型显存 | 吞吐量 | TTFT | 精度损失 |
|---|---|---|---|---|
| fp16 | 14 GB | 基准 | 基准 | 无 |
| int8 (bnb) | 8.5 GB | -5%  | +3% | 极低 |
| int4 (AWQ) | 5.2 GB | +45% | -22% | 低（MT-Bench: -0.3） |

**推荐**：对延迟敏感的 C 端产品用 fp16；资源紧张的场景用 AWQ int4，
精度损失在业务可接受范围内（MT-Bench 约 -0.3 分）。

---

### 坑 #6：`trust-remote-code` 引发的安全告警

**现象**：部署 Qwen 模型必须加 `--trust-remote-code`，
但公司安全扫描会把这个 flag 标记为"高风险"。

**解法**：
1. 在内网 HuggingFace mirror 上部署经过审计的模型权重
2. 使用 `--trust-remote-code` 前，先用 `git diff` 审查模型 repo 中的 `modeling_*.py` 文件
3. 或改用 vLLM 原生支持（不需要 trust-remote-code）的模型，如 LLaMA 系列

---

### 坑 #7：流式响应中 `usage` 字段默认不返回

**现象**：用 streaming 模式时，想统计 prompt token 数和 output token 数，
但 `data.usage` 字段为 `null`。

**解法**：请求时加上 `stream_options: {"include_usage": true}`：
```json
{
  "stream": true,
  "stream_options": {"include_usage": true}
}
```
这样最后一个非 `[DONE]` 的 chunk 会包含完整的 `usage` 字段。

---

## 性能调优 Checklist

在跑 benchmark 之前，把这个清单过一遍：

- [ ] `--gpu-memory-utilization` 设置合理（建议 0.85~0.90）
- [ ] `--max-model-len` 匹配实际业务需求，不要设超大值
- [ ] 长 prompt 混合场景：开启 `--enable-chunked-prefill`
- [ ] 多卡场景：先测 TP=1 和 TP=2 的性能差异，再决定 TP 配置
- [ ] 量化方案选型：优先考虑 AWQ，而非 bitsandbytes
- [ ] 压测时用 streaming 模式，准确测量 TTFT
- [ ] 记录 GPU 显存、利用率：`nvidia-smi dmon -s um -d 1`

---

## 结论

vLLM 的 continuous batching + PagedAttention 在实际生产环境中表现稳定，
核心优化点按优先级排序：

1. **优先调 `max-model-len`**：最直接影响 KV cache 空间
2. **开 chunked-prefill**：混合长短 prompt 场景必开
3. **量化选 AWQ**：显存收益和性能提升远好于 int8
4. **TP 按并发量匹配**：不是越多越好

---

*所有代码和 benchmark 脚本见：https://github.com/your-name/vllm-benchmark*
