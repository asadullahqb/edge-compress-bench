"""Publication-grade pruning Pareto, channel retention, and per-class plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {
    "dense_baseline": "Dense Baseline",
    "unstructured_l1_50": "Unstructured L1 (50%)",
    "structured_l1_35_oneshot": "Structured L1 (35%, One-Shot)",
    "structured_l1_35_finetuned": "Structured L1 (35%, Fine-Tuned)",
    "structured_taylor_40_iter": "Taylor Iter (40%, Fine-Tuned)",
}
COLORS = {
    "dense_baseline": "#334155",
    "unstructured_l1_50": "#94a3b8",
    "structured_l1_35_oneshot": "#ef4444",
    "structured_l1_35_finetuned": "#0ea5e9",
    "structured_taylor_40_iter": "#10b981",
}


def plot_pareto_flops_accuracy(report: Dict[str, Any], out_path: Path) -> None:
    """Plot Top-1 Accuracy vs. MACs (M) across pruning strategies."""
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    methods = report["methods"]
    xs = [m["macs_m"] for m in methods.values()]
    ys = [m["top1_accuracy"] * 100.0 for m in methods.values()]

    offsets = {
        "dense_baseline": (10, 18, "left"),
        "unstructured_l1_50": (10, -32, "left"),
        "structured_l1_35_oneshot": (12, -16, "left"),
        "structured_l1_35_finetuned": (0, 22, "center"),
        "structured_taylor_40_iter": (12, -28, "left"),
    }
    for key, m in methods.items():
        x = m["macs_m"]
        y = m["top1_accuracy"] * 100.0
        spd = m["cpu_speedup"]
        marker = "D" if key == "structured_taylor_40_iter" else "o"
        size = 150 if key == "structured_taylor_40_iter" else 110
        ax.scatter(
            x,
            y,
            s=size,
            color=COLORS[key],
            edgecolor="white",
            linewidth=1.5,
            marker=marker,
            zorder=4,
        )
        dx, dy, ha = offsets.get(key, (0, 16, "center"))
        ax.annotate(
            f"{LABELS[key]}\n({m['macs_m']:.1f}M MACs, {spd:.2f}x CPU)",
            (x, y),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=8.0,
            fontweight="bold" if key == "structured_taylor_40_iter" else "normal",
            arrowprops={"arrowstyle": "-", "color": "#cbd5e1", "lw": 0.9},
        )

    x_span = max(max(xs) - min(xs), 1.0)
    y_span = max(max(ys) - min(ys), 5.0)
    ax.set_xlim(max(xs) + x_span * 0.25, max(0.0, min(xs) - x_span * 0.28))
    ax.set_ylim(min(ys) - y_span * 0.24, max(ys) + y_span * 0.26)
    ax.set_xlabel(
        "Compute Cost (Million MACs)  →  smaller is better", fontsize=10, fontweight="bold"
    )
    ax.set_ylabel("Top-1 Validation Accuracy (%)", fontsize=10, fontweight="bold")
    ax.set_title(
        f"Structured Pruning Accuracy–Compute Tradeoff  •  {report['dataset']}",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_channel_retention(report: Dict[str, Any], out_path: Path) -> None:
    """Bar chart showing physical conv channel counts before vs. after structured pruning."""
    dense_w = report["methods"]["dense_baseline"]["widths"]
    l1_w = report["methods"]["structured_l1_35_finetuned"]["widths"]
    tay_w = report["methods"]["structured_taylor_40_iter"]["widths"]
    layers = [f"Conv {i+1}" for i in range(len(dense_w))]
    x = np.arange(len(layers))
    w = 0.26

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.bar(x - w, dense_w, width=w, color=COLORS["dense_baseline"], label="Dense")
    ax.bar(x, l1_w, width=w, color=COLORS["structured_l1_35_finetuned"], label="L1 Pruned (35%)")
    ax.bar(
        x + w, tay_w, width=w, color=COLORS["structured_taylor_40_iter"], label="Taylor Iter (40%)"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(layers, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Physical Output Channels", fontsize=10, fontweight="bold")
    ax.set_title(
        "Physical Conv Layer Widths Before & After Pruning", fontsize=11, fontweight="bold"
    )
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_per_class_accuracy(report: Dict[str, Any], out_path: Path) -> None:
    """Per-class accuracy comparison across Dense, One-Shot L1, and Iterative Taylor."""
    classes = report["class_names"]
    keys = ["dense_baseline", "structured_l1_35_oneshot", "structured_taylor_40_iter"]
    x = np.arange(len(classes))
    w = 0.26

    fig, ax = plt.subplots(figsize=(10.6, 4.8))
    for i, key in enumerate(keys):
        vals = [report["methods"][key]["per_class_accuracy"][c] * 100.0 for c in classes]
        offset = (i - 1) * w
        ax.bar(x + offset, vals, width=w * 0.94, color=COLORS[key], label=LABELS[key])

    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Class Accuracy (%)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_title(
        f"Per-Class Accuracy Retention  •  {report['dataset']}",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, frameon=False, fontsize=8.8)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def generate_all_plots(report: Dict[str, Any], plots_dir: str | Path) -> list[Path]:
    d = Path(plots_dir)
    d.mkdir(parents=True, exist_ok=True)
    paths = [
        d / "pareto_flops_accuracy.png",
        d / "channel_retention.png",
        d / "per_class_accuracy.png",
    ]
    plot_pareto_flops_accuracy(report, paths[0])
    plot_channel_retention(report, paths[1])
    plot_per_class_accuracy(report, paths[2])
    return paths
