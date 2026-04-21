"""
结果可视化脚本
生成：吞吐量对比图、延迟分布图、TTFT 对比图
用法：python scripts/plot_results.py --results-dir results/
"""

import argparse
import json
import glob
import os
import sys

try:
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import numpy as np
except ImportError:
    print("请先安装依赖: pip install matplotlib numpy")
    sys.exit(1)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
})

COLORS = ["#1D9E75", "#7F77DD", "#D85A30", "#378ADD", "#BA7517"]


def load_results(results_dir: str) -> dict[str, list[dict]]:
    """加载所有实验结果，按 tag 分组"""
    all_data: dict[str, list[dict]] = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "bench_*.json"))):
        with open(path) as f:
            rows = json.load(f)
        for row in rows:
            tag = row.get("tag", os.path.basename(path))
            all_data.setdefault(tag, []).append(row)
    return all_data


def plot_throughput(data: dict, out_dir: str):
    """吞吐量 vs 并发度"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for idx, (tag, rows) in enumerate(data.items()):
        rows = sorted(rows, key=lambda r: r["concurrency"])
        xs = [r["concurrency"] for r in rows]
        rps = [r["throughput_rps"] for r in rows]
        tok = [r["throughput_tokens"] for r in rows]
        color = COLORS[idx % len(COLORS)]

        axes[0].plot(xs, rps, marker="o", label=tag, color=color, linewidth=2)
        axes[1].plot(xs, tok, marker="o", label=tag, color=color, linewidth=2)

    for ax, title, ylabel in zip(
        axes,
        ["请求吞吐量 (req/s)", "Token 吞吐量 (tok/s)"],
        ["Requests / sec", "Output tokens / sec"],
    ):
        ax.set_title(title, fontsize=12, pad=8)
        ax.set_xlabel("并发度 (concurrency)")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.legend(fontsize=9)

    fig.tight_layout()
    path = os.path.join(out_dir, "throughput.png")
    fig.savefig(path, bbox_inches="tight")
    print(f"已保存: {path}")
    plt.close(fig)


def plot_latency(data: dict, out_dir: str):
    """P50 / P99 延迟 vs 并发度"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for idx, (tag, rows) in enumerate(data.items()):
        rows = sorted(rows, key=lambda r: r["concurrency"])
        xs  = [r["concurrency"] for r in rows]
        p50 = [r["latency_p50"] * 1000 for r in rows]   # → ms
        p99 = [r["latency_p99"] * 1000 for r in rows]
        color = COLORS[idx % len(COLORS)]

        axes[0].plot(xs, p50, marker="o", label=tag, color=color, linewidth=2)
        axes[1].plot(xs, p99, marker="o", label=tag, color=color, linewidth=2, linestyle="--")

    for ax, title in zip(axes, ["P50 端到端延迟 (ms)", "P99 端到端延迟 (ms)"]):
        ax.set_title(title, fontsize=12, pad=8)
        ax.set_xlabel("并发度 (concurrency)")
        ax.set_ylabel("Latency (ms)")
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.legend(fontsize=9)

    fig.tight_layout()
    path = os.path.join(out_dir, "latency.png")
    fig.savefig(path, bbox_inches="tight")
    print(f"已保存: {path}")
    plt.close(fig)


def plot_ttft(data: dict, out_dir: str):
    """TTFT (Time To First Token) 对比"""
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for idx, (tag, rows) in enumerate(data.items()):
        rows = sorted(rows, key=lambda r: r["concurrency"])
        xs   = [r["concurrency"] for r in rows]
        p50  = [r["ttft_p50"] * 1000 for r in rows]
        color = COLORS[idx % len(COLORS)]
        ax.plot(xs, p50, marker="s", label=tag, color=color, linewidth=2)

    ax.set_title("TTFT P50 (Time To First Token)", fontsize=12, pad=8)
    ax.set_xlabel("并发度 (concurrency)")
    ax.set_ylabel("TTFT (ms)")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.legend(fontsize=9)

    fig.tight_layout()
    path = os.path.join(out_dir, "ttft.png")
    fig.savefig(path, bbox_inches="tight")
    print(f"已保存: {path}")
    plt.close(fig)


def print_summary_table(data: dict):
    """在终端打印汇总表格"""
    print("\n" + "=" * 72)
    print(f"{'tag':<20} {'conc':>5} {'RPS':>8} {'tok/s':>8} {'P50ms':>8} {'P99ms':>8} {'TTFT ms':>9}")
    print("-" * 72)
    for tag, rows in data.items():
        for r in sorted(rows, key=lambda x: x["concurrency"]):
            print(
                f"{tag:<20} {r['concurrency']:>5} "
                f"{r['throughput_rps']:>8.1f} "
                f"{r['throughput_tokens']:>8.0f} "
                f"{r['latency_p50']*1000:>8.0f} "
                f"{r['latency_p99']*1000:>8.0f} "
                f"{r['ttft_p50']*1000:>9.0f}"
            )
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(args.results_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)

    data = load_results(args.results_dir)
    if not data:
        print(f"在 {args.results_dir} 下没有找到 bench_*.json 文件")
        sys.exit(1)

    print(f"加载了 {len(data)} 组实验：{list(data.keys())}")
    print_summary_table(data)

    plot_throughput(data, out_dir)
    plot_latency(data, out_dir)
    plot_ttft(data, out_dir)

    print(f"\n所有图表已保存至 {out_dir}/")


if __name__ == "__main__":
    main()
