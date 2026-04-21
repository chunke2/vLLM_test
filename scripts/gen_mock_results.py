"""
Mock 数据生成器 —— 在没有 GPU 的情况下模拟真实实验结果
用于本地开发 plot_results.py 时验证图表逻辑

用法：python scripts/gen_mock_results.py
"""

import json
import os
import random
import math

random.seed(42)

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def simulate_bench(
    tag: str,
    concurrency_levels: list[int],
    # 基准性能参数（单并发时的值）
    base_rps: float = 2.0,
    base_tok_s: float = 80.0,
    base_p50_ms: float = 500.0,
    base_ttft_ms: float = 150.0,
    # TP 扩展效率（>1 表示多卡有加速）
    tp_scale: float = 1.0,
    requests_per_level: int = 100,
) -> list[dict]:
    rows = []
    for c in concurrency_levels:
        # 吞吐量随并发近似线性增长，但有饱和（Amdahl 定律风格）
        eff = tp_scale / (1 + 0.08 * math.log2(max(c, 1)))
        rps = base_rps * c * eff
        rps = min(rps, base_rps * 28 * tp_scale)   # 饱和上限

        tok_s = base_tok_s * c * eff
        tok_s = min(tok_s, base_tok_s * 28 * tp_scale)

        # 延迟：并发低时接近单请求延迟，高并发时排队增大
        queue_factor = 1 + max(0, c - 4) * 0.15
        p50 = base_p50_ms * queue_factor * (1 / tp_scale) * random.uniform(0.95, 1.05)
        p99 = p50 * random.uniform(2.0, 3.5)

        ttft = base_ttft_ms * queue_factor * (1 / tp_scale) * random.uniform(0.92, 1.08)
        ttft_p99 = ttft * random.uniform(2.5, 4.0)
        tpot = (p50 - ttft) / max(50, 1)   # 粗略

        rows.append({
            "tag": tag,
            "concurrency": c,
            "total_requests": requests_per_level,
            "success_count": requests_per_level - random.randint(0, 1),
            "throughput_rps": round(rps, 2),
            "throughput_tokens": round(tok_s, 1),
            "latency_p50": round(p50 / 1000, 4),
            "latency_p99": round(p99 / 1000, 4),
            "ttft_p50": round(ttft / 1000, 4),
            "ttft_p99": round(ttft_p99 / 1000, 4),
            "tpot_mean": round(tpot / 1000, 5),
        })
    return rows


CONCURRENCIES = [1, 2, 4, 8, 16, 32]

experiments = {
    # tag               base_rps  tok/s   p50ms  ttft  tp_scale
    "tp1_fp16":  dict(base_rps=2.0,  base_tok_s=80,  base_p50_ms=480, base_ttft_ms=140, tp_scale=1.0),
    "tp2_fp16":  dict(base_rps=3.2,  base_tok_s=128, base_p50_ms=380, base_ttft_ms=115, tp_scale=1.6),
    "tp4_fp16":  dict(base_rps=4.5,  base_tok_s=175, base_p50_ms=310, base_ttft_ms=95,  tp_scale=2.2),
    "tp1_int8":  dict(base_rps=2.4,  base_tok_s=95,  base_p50_ms=430, base_ttft_ms=125, tp_scale=1.0),
    "tp1_int4":  dict(base_rps=3.0,  base_tok_s=115, base_p50_ms=380, base_ttft_ms=105, tp_scale=1.0),
}

for tag, kwargs in experiments.items():
    rows = simulate_bench(tag=tag, concurrency_levels=CONCURRENCIES, **kwargs)
    out_path = os.path.join(RESULTS_DIR, f"bench_{tag}.json")
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"已生成 mock 数据: {out_path}")

print("\nMock 数据生成完毕，运行 plot_results.py 验证图表")
