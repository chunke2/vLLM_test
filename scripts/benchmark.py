"""
vLLM 高并发推理基准测试
测量指标：TTFT、TPOT、吞吐量、P50/P99 延迟
用法：python benchmark.py --concurrency 1 4 8 16 32 --output results/bench.json
"""

import asyncio
import argparse
import json
import time
import statistics
from dataclasses import dataclass, asdict
from typing import Optional
import aiohttp


# ── 数据结构 ─────────────────────────────────────────────────
@dataclass
class RequestResult:
    prompt_tokens: int
    output_tokens: int
    ttft: float          # Time To First Token (秒)
    tpot: float          # Time Per Output Token (秒/token)
    total_latency: float # 端到端延迟 (秒)
    success: bool
    error: Optional[str] = None


@dataclass
class BenchmarkResult:
    concurrency: int
    total_requests: int
    success_count: int
    throughput_rps: float       # requests/sec
    throughput_tokens: float    # output tokens/sec
    latency_p50: float
    latency_p99: float
    ttft_p50: float
    ttft_p99: float
    tpot_mean: float


# ── 单次请求（streaming 模式，用于准确测量 TTFT）─────────────
async def single_request(
    session: aiohttp.ClientSession,
    url: str,
    prompt: str,
    max_tokens: int = 256,
) -> RequestResult:
    payload = {
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": 0.0,   # 固定温度，结果可复现
    }

    t_start = time.perf_counter()
    t_first_token = None
    output_tokens = 0
    prompt_tokens = 0

    try:
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=120)) as resp:
            if resp.status != 200:
                body = await resp.text()
                return RequestResult(0, 0, 0, 0, 0, False, f"HTTP {resp.status}: {body[:200]}")

            async for line in resp.content:
                line = line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                # 记录第一个 token 的时间
                if t_first_token is None:
                    t_first_token = time.perf_counter()

                # 统计 token 数（usage 字段在最后一个 chunk）
                usage = chunk.get("usage") or {}
                if usage:
                    prompt_tokens = usage.get("prompt_tokens", 0)
                    output_tokens = usage.get("completion_tokens", 0)
                else:
                    # 没有 usage 字段时，按 delta 内容估算
                    delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content", "")
                    if delta:
                        output_tokens += 1  # 粗略估算

        t_end = time.perf_counter()
        if t_first_token is None:
            t_first_token = t_end

        ttft = t_first_token - t_start
        total = t_end - t_start
        # TPOT = 从第一个 token 到结束的时间 / (output_tokens - 1)
        decode_tokens = max(output_tokens - 1, 1)
        tpot = (t_end - t_first_token) / decode_tokens

        return RequestResult(prompt_tokens, output_tokens, ttft, tpot, total, True)

    except asyncio.TimeoutError:
        return RequestResult(0, 0, 0, 0, 0, False, "Timeout")
    except Exception as e:
        return RequestResult(0, 0, 0, 0, 0, False, str(e))


# ── 并发压测主逻辑 ─────────────────────────────────────────
async def run_concurrency_level(
    base_url: str,
    prompts: list[str],
    concurrency: int,
    total_requests: int,
) -> BenchmarkResult:
    print(f"\n[concurrency={concurrency}] 开始压测，共 {total_requests} 个请求...")
    semaphore = asyncio.Semaphore(concurrency)
    results: list[RequestResult] = []

    async def bounded_request(prompt: str) -> RequestResult:
        async with semaphore:
            return await single_request(session, f"{base_url}/v1/chat/completions", prompt)

    connector = aiohttp.TCPConnector(limit=concurrency + 4)
    async with aiohttp.ClientSession(connector=connector) as session:
        # 轮询使用 prompts
        tasks = [
            bounded_request(prompts[i % len(prompts)])
            for i in range(total_requests)
        ]
        t0 = time.perf_counter()
        results = await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - t0

    # ── 统计 ──
    success = [r for r in results if r.success]
    if not success:
        print(f"  [警告] 全部请求失败！")
        return BenchmarkResult(concurrency, total_requests, 0, 0, 0, 0, 0, 0, 0, 0)

    latencies = [r.total_latency for r in success]
    ttfts     = [r.ttft for r in success]
    tpots     = [r.tpot for r in success]
    total_out_tokens = sum(r.output_tokens for r in success)

    result = BenchmarkResult(
        concurrency=concurrency,
        total_requests=total_requests,
        success_count=len(success),
        throughput_rps=len(success) / elapsed,
        throughput_tokens=total_out_tokens / elapsed,
        latency_p50=statistics.median(latencies),
        latency_p99=sorted(latencies)[int(len(latencies) * 0.99)],
        ttft_p50=statistics.median(ttfts),
        ttft_p99=sorted(ttfts)[int(len(ttfts) * 0.99)],
        tpot_mean=statistics.mean(tpots),
    )

    print(
        f"  成功率: {len(success)}/{total_requests} | "
        f"吞吐: {result.throughput_rps:.1f} req/s ({result.throughput_tokens:.0f} tok/s) | "
        f"P50 延迟: {result.latency_p50*1000:.0f}ms | "
        f"P99 延迟: {result.latency_p99*1000:.0f}ms | "
        f"TTFT P50: {result.ttft_p50*1000:.0f}ms"
    )
    return result


# ── 入口 ──────────────────────────────────────────────────
async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 8, 16, 32])
    parser.add_argument("--requests-per-level", type=int, default=100)
    parser.add_argument("--output", default="results/bench.json")
    parser.add_argument("--tag", default="baseline", help="本次实验标签，写入结果文件")
    args = parser.parse_args()

    # 测试用 prompts（覆盖不同长度）
    prompts = [
        "用三句话介绍向量数据库的核心原理。",
        "请解释 PagedAttention 是什么，以及它如何解决 KV cache 内存碎片问题。",
        "写一个 Python 函数，实现带重试逻辑的 HTTP 请求，支持指数退避。",
        "对比 BM25 和 Dense Retrieval 在 RAG 场景下的优劣势，各写 3 点。",
        "什么是 continuous batching？它相比静态 batching 有哪些优势？请详细说明调度策略。",
    ]

    all_results = []
    for c in args.concurrency:
        r = await run_concurrency_level(
            args.base_url, prompts, c, args.requests_per_level
        )
        d = asdict(r)
        d["tag"] = args.tag
        all_results.append(d)

    import os
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存至 {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
