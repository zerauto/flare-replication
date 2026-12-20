"""Generate presentation-ready bar charts from results.csv."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Configure clean sans-serif font with Traditional Chinese support on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

METHODS = ["no_retrieval", "single_rag", "flare_direct", "flare_no_mask"]
LABELS = ["No Retrieval", "Single RAG", "FLARE-direct", "FLARE (No Mask)"]


def load_summary(csv_path: Path) -> dict[str, dict[str, float]]:
    by_method: dict[str, list[dict[str, str]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            by_method[row["method"]].append(row)

    summary: dict[str, dict[str, float]] = {}
    for m in METHODS:
        rows = by_method[m]
        n = len(rows)
        summary[m] = {
            "count": n,
            "em": sum(float(r["em"]) for r in rows) / n * 100.0,
            "f1": sum(float(r["f1"]) for r in rows) / n * 100.0,
            "latency_sec": sum(float(r["latency_sec"]) for r in rows) / n,
            "generated_tokens": sum(float(r["generated_tokens"]) for r in rows) / n,
            "num_retrievals": sum(float(r["num_retrievals"]) for r in rows) / n,
        }
    return summary


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#B0B0B0")
    ax.set_axisbelow(True)


def plot_em_f1(summary: dict[str, dict[str, float]], out_path: Path) -> None:
    em_vals = [summary[m]["em"] for m in METHODS]
    f1_vals = [summary[m]["f1"] for m in METHODS]

    x = np.arange(len(METHODS))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=300)
    bars_em = ax.bar(
        x - width / 2, em_vals, width, label="EM (%)", color="#4C78A8", edgecolor="white", linewidth=0.8
    )
    bars_f1 = ax.bar(
        x + width / 2, f1_vals, width, label="F1 (%)", color="#F58518", edgecolor="white", linewidth=0.8
    )

    style_axes(ax)
    ax.set_title("2WikiMultihopQA (N=30)：四種方法 EM 與 F1 分數對比", fontsize=14, fontweight="bold", pad=14)
    ax.set_ylabel("分數 (%)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=11)
    ax.set_ylim(0, max(max(em_vals), max(f1_vals)) + 8)
    ax.legend(frameon=False, fontsize=11, loc="upper right")

    for bars in (bars_em, bars_f1):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color="#333333",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_latency_tokens(summary: dict[str, dict[str, float]], out_path: Path) -> None:
    lat_vals = [summary[m]["latency_sec"] for m in METHODS]
    tok_vals = [summary[m]["generated_tokens"] for m in METHODS]

    x = np.arange(len(METHODS))
    colors_lat = ["#72B7B2", "#72B7B2", "#E45756", "#E45756"]
    colors_tok = ["#54A24B", "#54A24B", "#B279A2", "#B279A2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)

    # Subplot 1: Average Latency (sec)
    bars1 = ax1.bar(x, lat_vals, width=0.52, color=colors_lat, edgecolor="white", linewidth=0.8)
    style_axes(ax1)
    ax1.set_title("平均延遲時間（秒 / 題）", fontsize=13, fontweight="bold", pad=12)
    ax1.set_ylabel("秒 (sec)", fontsize=11)
    ax1.set_xticks(x)
    ax1.set_xticklabels(LABELS, fontsize=10, rotation=10)
    ax1.set_ylim(0, max(lat_vals) * 1.2)
    for bar in bars1:
        h = bar.get_height()
        ax1.annotate(
            f"{h:.2f}s",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#333333",
        )

    # Subplot 2: Average Generated Tokens
    bars2 = ax2.bar(x, tok_vals, width=0.52, color=colors_tok, edgecolor="white", linewidth=0.8)
    style_axes(ax2)
    ax2.set_title("平均生成 Token 數（tokens / 題）", fontsize=13, fontweight="bold", pad=12)
    ax2.set_ylabel("Tokens", fontsize=11)
    ax2.set_xticks(x)
    ax2.set_xticklabels(LABELS, fontsize=10, rotation=10)
    ax2.set_ylim(0, max(tok_vals) * 1.2)
    for bar in bars2:
        h = bar.get_height()
        ax2.annotate(
            f"{h:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#333333",
        )

    fig.suptitle("2WikiMultihopQA (N=30)：四種方法推論成本對比", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent
    summary = load_summary(root / "results.csv")
    plot_em_f1(summary, root / "chart_em_f1.png")
    plot_latency_tokens(summary, root / "chart_latency_tokens.png")
    print("Saved chart_em_f1.png and chart_latency_tokens.png successfully!")


if __name__ == "__main__":
    main()
