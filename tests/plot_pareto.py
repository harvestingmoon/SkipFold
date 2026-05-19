#!/usr/bin/env python3
"""
plot_pareto.py — Conference-ready Pareto Frontier plot for Warm-Start Recycling.

Reads pareto_results.json and generates a publication-quality plot showing
that Warm-Start Recycling extracts more structural accuracy per block than
simply reducing the number of recycling iterations.

Usage:
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate kernel
    cd /home/ubuntu/openfold-3/openfoldkernels
    python3 tests/plot_pareto.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── Configuration ──────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = REPO_ROOT / "tests" / "pareto_results.json"
OUTPUT_PLOT = REPO_ROOT / "tests" / "pareto_frontier.pdf"
OUTPUT_PLOT_PNG = REPO_ROOT / "tests" / "pareto_frontier.png"

# AAAI-friendly matplotlib style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def compute_effective_blocks(config: dict) -> int | None:
    """Compute effective blocks from config or block_count field."""
    bc = config.get("block_count")
    if bc is not None and bc > 0:
        return int(bc)

    # Fallback: compute from schedule
    nr = config.get("num_recycles", 3)
    schedule = config.get("warmstart_schedule", "none")
    total_iters = nr + 1

    if schedule == "none":
        return total_iters * 48

    skips = [int(x.strip()) for x in schedule.split(",")]
    while len(skips) < total_iters:
        skips.append(skips[-1] if skips else 0)
    skips = skips[:total_iters]

    return sum(48 - min(s, 40) for s in skips)


def main():
    # ── Load data ───────────────────────────────────────────────────────
    if not RESULTS_JSON.exists():
        print(f"Error: {RESULTS_JSON} not found. Run run_pareto_eval.py first.")
        sys.exit(1)

    with open(RESULTS_JSON) as f:
        all_results = json.load(f)

    if not all_results:
        print("Error: No results in JSON.")
        sys.exit(1)

    # ── Separate baseline vs warm-start ──────────────────────────────────
    baseline_pts = []
    warmstart_pts = []

    for r in all_results:
        if not r.get("success"):
            continue
        blocks = compute_effective_blocks(r)
        if blocks is None:
            continue

        tm = r.get("tm_score")
        time_ms = r.get("pairformer_time_ms")
        if tm is None or time_ms is None:
            continue

        pt = {
            "label": r["label"],
            "blocks": blocks,
            "time_ms": time_ms,
            "tm_score": tm,
            "schedule": r.get("warmstart_schedule", "none"),
        }

        if r.get("warmstart_schedule", "none") == "none":
            baseline_pts.append(pt)
        else:
            warmstart_pts.append(pt)

    if not baseline_pts or not warmstart_pts:
        print(f"Error: Need both baseline ({len(baseline_pts)}) and warm-start "
              f"({len(warmstart_pts)}) points. Check results.")
        sys.exit(1)

    # Sort by blocks
    baseline_pts.sort(key=lambda p: p["blocks"])
    warmstart_pts.sort(key=lambda p: p["blocks"])

    # ── Create figure ───────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # ── Panel 1: TM-score vs Blocks ─────────────────────────────────────
    _plot_pareto_panel(
        ax1,
        baseline_pts,
        warmstart_pts,
        x_key="blocks",
        x_label="PairFormer Blocks Executed",
        title="(a) Structural Accuracy vs Compute Budget",
    )

    # ── Panel 2: TM-score vs Latency ────────────────────────────────────
    _plot_pareto_panel(
        ax2,
        baseline_pts,
        warmstart_pts,
        x_key="time_ms",
        x_label="PairFormer Inference Latency (ms)",
        title="(b) Structural Accuracy vs Wall-Clock Time",
    )

    # ── Suptitle ────────────────────────────────────────────────────────
    fig.suptitle(
        "Warm-Start Recycling: Pareto-Optimal Speed-Accuracy Tradeoff",
        fontsize=15, fontweight="bold", y=1.02,
    )

    plt.tight_layout()

    # ── Save ────────────────────────────────────────────────────────────
    for fmt, path in [("pdf", OUTPUT_PLOT), ("png", OUTPUT_PLOT_PNG)]:
        fig.savefig(path, format=fmt)
        print(f"  Saved → {path}")

    print(f"\n  Baseline points: {len(baseline_pts)}")
    print(f"  Warm-Start points: {len(warmstart_pts)}")
    plt.close()


def _plot_pareto_panel(
    ax,
    baseline_pts: list[dict],
    warmstart_pts: list[dict],
    x_key: str,
    x_label: str,
    title: str,
):
    """Plot one panel of the Pareto frontier."""
    # ── Baseline curve ──────────────────────────────────────────────────
    b_x = [p[x_key] for p in baseline_pts]
    b_y = [p["tm_score"] for p in baseline_pts]

    ax.plot(b_x, b_y, "s-", color="gray", linewidth=1.8, markersize=9,
            markerfacecolor="white", markeredgewidth=1.5,
            label="Standard Trunk Scaling\n(reduce recycling iters)", zorder=2)

    # Annotate baseline points
    for p in baseline_pts:
        ax.annotate(
            p["label"].replace("Baseline-", ""),
            (p[x_key], p["tm_score"]),
            textcoords="offset points",
            xytext=(8, -4),
            fontsize=7.5, color="gray",
            ha="left", va="top",
        )

    # ── Warm-Start curve ────────────────────────────────────────────────
    ws_x = [p[x_key] for p in warmstart_pts]
    ws_y = [p["tm_score"] for p in warmstart_pts]

    ax.plot(ws_x, ws_y, "D-", color="#D62728", linewidth=2.2, markersize=9,
            markerfacecolor="#FF6B6B", markeredgewidth=1.5,
            label="Warm-Start Recycling\n(skip early blocks in\nlater iterations)", zorder=3)

    # Annotate warm-start points with schedule
    for p in warmstart_pts:
        sched_label = p.get("schedule", "").replace(",", "-")
        display = f"WS ({sched_label})"
        ax.annotate(
            display,
            (p[x_key], p["tm_score"]),
            textcoords="offset points",
            xytext=(10, 12),
            fontsize=7.5, color="#D62728", fontweight="bold",
            ha="left", va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                      edgecolor="#D62728", alpha=0.7),
        )

    # ── Pareto-optimal highlight ───────────────────────────────────────
    # Combine and compute Pareto front
    all_pts = baseline_pts + warmstart_pts
    pareto_x, pareto_y = _compute_pareto_front(all_pts, x_key, "tm_score")
    if pareto_x:
        ax.plot(pareto_x, pareto_y, "--", color="black", linewidth=1.0,
                alpha=0.5, label="Pareto frontier", zorder=1)

    # ── Styling ─────────────────────────────────────────────────────────
    ax.set_xlabel(x_label, fontweight="bold")
    ax.set_ylabel("TM-score vs Baseline 4-Iter", fontweight="bold")
    ax.set_title(title, fontweight="bold", fontsize=12)
    ax.legend(loc="lower right", framealpha=0.9, edgecolor="gray")

    # Y-axis: start from a reasonable floor
    y_min = max(0.75, min(p["tm_score"] for p in all_pts) - 0.05)
    ax.set_ylim(y_min, 1.02)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.3f'))

    # Format x-axis
    if x_key == "time_ms":
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda v, _: f"{v:.0f}"))
    else:
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda v, _: f"{int(v)}"))


def _compute_pareto_front(
    points: list[dict],
    x_key: str,
    y_key: str,
) -> tuple[list[float], list[float]]:
    """Compute Pareto-optimal points (maximize y, minimize x)."""
    if not points:
        return [], []

    # Sort by x ascending, then y descending
    sorted_pts = sorted(points, key=lambda p: (p[x_key], -p[y_key]))

    pareto_x, pareto_y = [], []
    best_y = -float("inf")

    for p in sorted_pts:
        if p[y_key] > best_y:
            best_y = p[y_key]
            pareto_x.append(p[x_key])
            pareto_y.append(p[y_key])

    return pareto_x, pareto_y


if __name__ == "__main__":
    main()
