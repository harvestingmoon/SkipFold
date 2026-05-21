#!/usr/bin/env python3
"""
plot_ablation.py — Mechanistic "Smoking Gun" Block-Skip Ablation Plot.

Reads sweep_block_skip.json and generates a publication-quality plot showing:
  1. Forward skip (early blocks) — the warm-start recycling curve
  2. Inverted skip (late blocks) — the negative control
  3. The "8-block floor" — algorithmic minimum enforced by recycle_pipeline.py
  4. The "phase transition" — where skipping too many blocks collapses accuracy

This plot builds the mechanistic narrative: early-layer redundancy is UNIQUE
to warm-start recycling, not a generic architectural property.

Usage:
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate kernel
    cd /home/ubuntu/openfold-3/openfoldkernels
    python3 tests/plot_ablation.py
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
RESULTS_JSON = REPO_ROOT / "tests" / "sweep_block_skip.json"
OUTPUT_PLOT = REPO_ROOT / "tests" / "ablation_block_skip.pdf"
OUTPUT_PLOT_PNG = REPO_ROOT / "tests" / "ablation_block_skip.png"

# AAAI / Nature-style matplotlib rcParams
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 14,
    "axes.titlesize": 15,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.linewidth": 1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_results(json_path: Path) -> dict:
    """Load sweep results and organize by type."""
    with open(json_path) as f:
        data = json.load(f)

    forward = []
    inverted = []
    ref_1iter = None
    ref_2iter = None

    for r in data:
        if not r.get("success"):
            continue
        if r["label"] == "ref_1iter":
            ref_1iter = r
        elif r["label"] == "ref_2iter":
            ref_2iter = r
        elif r["label"].startswith("forward_"):
            forward.append(r)
        elif r["label"].startswith("inverted_"):
            inverted.append(r)

    forward.sort(key=lambda x: x["skip_value"])
    inverted.sort(key=lambda x: x["skip_value"])

    return {
        "forward": forward,
        "inverted": inverted,
        "ref_1iter": ref_1iter,
        "ref_2iter": ref_2iter,
    }


def find_phase_transition(forward_pts: list[dict], threshold: float = 0.90) -> int | None:
    """Find the skip value where TM-score first drops below threshold."""
    for pt in forward_pts:
        tm = pt.get("tm_score")
        if tm is not None and tm < threshold:
            return pt["skip_value"]
    return None


def main():
    # ── Load data ───────────────────────────────────────────────────────
    if not RESULTS_JSON.exists():
        print(f"Error: {RESULTS_JSON} not found. Run sweep_block_skip.py first.")
        print("(If sweep is still running, wait for it to finish.)")
        sys.exit(1)

    results = load_results(RESULTS_JSON)
    forward = results["forward"]
    inverted = results["inverted"]
    ref_1iter = results["ref_1iter"]
    ref_2iter = results["ref_2iter"]

    if not forward or not inverted:
        print("Error: Need both forward and inverted sweep data.")
        sys.exit(1)

    # ── Extract data ────────────────────────────────────────────────────
    fwd_skip = [p["skip_value"] for p in forward]
    fwd_tm = [p.get("tm_score") for p in forward]
    fwd_time = [p.get("pairformer_time_ms") for p in forward]

    inv_skip = [p["skip_value"] for p in inverted]
    inv_tm = [p.get("tm_score") for p in inverted]
    inv_time = [p.get("pairformer_time_ms") for p in inverted]

    # Reference values
    ref1_tm = ref_1iter.get("tm_score") if ref_1iter else None
    ref2_tm = ref_2iter.get("tm_score") if ref_2iter else None
    ref1_time = ref_1iter.get("pairformer_time_ms") if ref_1iter else None

    # Find phase transition
    transition_k = find_phase_transition(forward, threshold=0.90)

    # ── Create figure ───────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # ═══════════════════════════════════════════════════════════════════
    # PANEL (a): TM-score vs Blocks Skipped
    # ═══════════════════════════════════════════════════════════════════
    _plot_tm_vs_skip(
        ax1, forward, inverted, ref_1iter, ref_2iter,
        fwd_skip, fwd_tm, inv_skip, inv_tm, ref1_tm, ref2_tm,
        transition_k,
    )

    # ═══════════════════════════════════════════════════════════════════
    # PANEL (b): TM-score vs Inference Latency
    # ═══════════════════════════════════════════════════════════════════
    _plot_tm_vs_latency(
        ax2, forward, inverted, ref_1iter,
        fwd_time, fwd_tm, inv_time, inv_tm, ref1_time, ref1_tm,
    )

    # ── Suptitle ────────────────────────────────────────────────────────
    fig.suptitle(
        "Block-Skip Ablation: T0271s6 (587 residues, H100 80GB)",
        fontsize=16, fontweight="bold", y=1.02,
    )

    plt.tight_layout()

    # ── Save ────────────────────────────────────────────────────────────
    for fmt, path in [("pdf", OUTPUT_PLOT), ("png", OUTPUT_PLOT_PNG)]:
        fig.savefig(path, format=fmt)
        print(f"  Saved → {path}")

    print(f"\n  Forward skip points: {len(forward)}")
    print(f"  Inverted skip points: {len(inverted)}")
    if transition_k is not None:
        print(f"  Phase transition at skip = {transition_k}")
    plt.close()


# ── Panel (a): TM-score vs Blocks Skipped ─────────────────────────────────

def _plot_tm_vs_skip(
    ax,
    forward, inverted,
    ref_1iter, ref_2iter,
    fwd_skip, fwd_tm, inv_skip, inv_tm,
    ref1_tm, ref2_tm,
    transition_k,
):
    """Panel (a): The mechanistic 'smoking gun' — TM-score vs blocks skipped."""

    # ── Forward skip curve (the warm-start story) ───────────────────────
    valid_fwd = [(k, t) for k, t in zip(fwd_skip, fwd_tm) if t is not None]
    if valid_fwd:
        fk, ft = zip(*valid_fwd)
        ax.plot(fk, ft, "o-", color="#D62728", linewidth=2.5, markersize=10,
                markerfacecolor="#FF6B6B", markeredgewidth=1.5,
                markeredgecolor="#B02020", zorder=5,
                label="Forward Skip (skip first $k$ blocks)\n"
                      "→ Warm-Start Recycling")

    # ── Inverted skip curve (negative control) ──────────────────────────
    valid_inv = [(k, t) for k, t in zip(inv_skip, inv_tm) if t is not None]
    if valid_inv:
        ik, it = zip(*valid_inv)
        ax.plot(ik, it, "s--", color="#7F7F7F", linewidth=2.0, markersize=9,
                markerfacecolor="white", markeredgewidth=1.8,
                markeredgecolor="#7F7F7F", zorder=4,
                label="Inverted Skip (skip last $k$ blocks)\n"
                      "→ Negative Control")

    # ── Reference lines ─────────────────────────────────────────────────
    # 1-Iter label: right portion of plot, above its line.
    # 2-Iter Full label: left portion of plot, below its line.
    # Using get_yaxis_transform() so x is an axes fraction and y is data units.
    if ref1_tm is not None:
        ax.axhline(y=ref1_tm, color="#1F77B4", linewidth=1.5, linestyle=":",
                   alpha=0.8, zorder=2)
        ax.text(0.92, ref1_tm + 0.013, f"1-Iter Baseline (TM={ref1_tm:.3f})",
                fontsize=8.5, color="#1F77B4", va="bottom", ha="left",
                fontweight="bold", transform=ax.get_yaxis_transform())

    if ref2_tm is not None:
        ax.axhline(y=ref2_tm, color="#2CA02C", linewidth=1.2, linestyle="--",
                   alpha=0.6, zorder=2)
        # Anchor the 2-iter label on the LEFT side so it stays clear of the
        # orange k=40 floor-entry box which sits near x≈40 (right-centre).
        ax.text(0.92, ref2_tm - 0.016, f"2-Iter Full (TM={ref2_tm:.3f})",
                fontsize=8.5, color="#2CA02C", va="top", ha="left",
                transform=ax.get_yaxis_transform())

    # ── Zone backgrounds (subtle) ────────────────────────────────────────
    # Zone A (0–7):  Input Processing — safe to skip
    ax.axvspan(0, 8, alpha=0.06, color="#2CA02C", zorder=0)
    # ax.text(4, 1.045, "Zone A\n(safe)", fontsize=7.5, color="#2CA02C",
    #         ha="center", va="top", fontweight="bold",
    #         transform=ax.get_xaxis_transform())

    # Zone B (8–27): Feature-Sensitive Routing — catastrophic to skip into
    ax.axvspan(8, 28, alpha=0.08, color="#D62728", zorder=0)
    # ax.text(18, 1.045, "Zone B\n(unstable)", fontsize=7.5, color="#D62728",
    #         ha="center", va="top", fontweight="bold",
    #         transform=ax.get_xaxis_transform())

    # Zone C (28–39): Refinement-Robust Tail — safe again
    ax.axvspan(28, 40, alpha=0.06, color="#1F77B4", zorder=0)
    # ax.text(34, 1.045, "Zone C\n(robust)", fontsize=7.5, color="#1F77B4",
    #         ha="center", va="top", fontweight="bold",
    #         transform=ax.get_xaxis_transform())

    # ── 8-block floor shading (40–48) ───────────────────────────────────
    # recycle_pipeline enforces min(48−k, 8) → for k ≥ 40, only 8 blocks
    # actually execute.  All k∈[40,48] therefore produce identical results.
    ax.axvspan(40, 48, alpha=0.10, color="orange", zorder=0)
    # ax.annotate(
    #     "8-block\nfloor",
    #     xy=(44, 0.96),
    #     fontsize=8, color="darkorange", fontweight="bold",
    #     ha="center", va="top",
    #     bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
    #               edgecolor="darkorange", alpha=0.90, linewidth=1.0),
    #     zorder=10,
    # )

    # ── Phase transition annotation ─────────────────────────────────────
    if transition_k is not None:
        ax.axvline(x=transition_k, color="purple", linewidth=1.2,
                   linestyle="-.", alpha=0.7, zorder=3)
        ax.annotate(
            f"Phase Transition\n(k ≈ {transition_k})",
            xy=(transition_k, 0.55),
            xytext=(transition_k - 12, 0.40),
            fontsize=9, color="purple", fontweight="bold",
            ha="center",
            arrowprops=dict(arrowstyle="->", color="purple",
                          connectionstyle="arc3,rad=0.3", lw=1.2),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="purple", alpha=0.85),
            zorder=10,
        )

    # ── Selective annotations on forward curve ──────────────────────────
    # Only annotate k=0 (starting point) and k=40 (floor entry / optimum).
    # The 8-block floor region is already described by the shaded span.
    for pt in forward:
        k = pt["skip_value"]
        tm = pt.get("tm_score")
        if tm is None:
            continue
        if k == 0:
            ax.annotate(
                f"Full 2-iter\n(TM={tm:.3f})",
                xy=(k, tm), xytext=(3, tm + 0.02),
                fontsize=8, color="#D62728", fontweight="bold",
                ha="left", va="bottom",
                arrowprops=dict(arrowstyle="->", color="#D62728", lw=0.8),
                zorder=10,
            )


    # ── Style ───────────────────────────────────────────────────────────
    ax.set_xlabel("Blocks Skipped in Iteration 1 ($k$)", fontweight="bold")
    ax.set_ylabel("TM-score vs Baseline 4-Iter", fontweight="bold")
    ax.set_title("(a) Structural Accuracy vs Blocks Skipped", fontweight="bold")
    ax.legend(loc="lower left", framealpha=0.9, edgecolor="gray",
              fontsize=9.5)

    ax.set_xlim(-1, 52)
    ax.set_ylim(-0.02, 1.08)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(4))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))


# ── Panel (b): TM-score vs Inference Latency ──────────────────────────────

def _plot_tm_vs_latency(
    ax,
    forward, inverted,
    ref_1iter,
    fwd_time, fwd_tm, inv_time, inv_tm,
    ref1_time, ref1_tm,
):
    """Panel (b): Same data, but x-axis = inference latency."""

    # ── Forward skip ────────────────────────────────────────────────────
    valid_fwd = [(t, tm) for t, tm in zip(fwd_time, fwd_tm)
                 if t is not None and tm is not None and t > 0]
    if valid_fwd:
        ft, ftm = zip(*valid_fwd)
        ax.plot(ft, ftm, "o-", color="#D62728", linewidth=2.5, markersize=10,
                markerfacecolor="#FF6B6B", markeredgewidth=1.5,
                markeredgecolor="#B02020", zorder=5,
                label="Forward Skip (warm-start)")

    # ── Inverted skip ───────────────────────────────────────────────────
    valid_inv = [(t, tm) for t, tm in zip(inv_time, inv_tm)
                 if t is not None and tm is not None and t > 0]
    if valid_inv:
        it_, itm = zip(*valid_inv)
        ax.plot(it_, itm, "s--", color="#7F7F7F", linewidth=2.0, markersize=9,
                markerfacecolor="white", markeredgewidth=1.8,
                markeredgecolor="#7F7F7F", zorder=4,
                label="Inverted Skip (negative control)")

    # ── 1-iteration reference ───────────────────────────────────────────
    if ref1_time is not None and ref1_tm is not None:
        ax.scatter([ref1_time], [ref1_tm], marker="*", s=250,
                   color="#1F77B4", edgecolors="black", linewidth=0.8,
                   zorder=10, label="1-Iter Baseline (no recycle)")

    # ── Pareto-optimal annotations ──────────────────────────────────────
    # Only label key inflection / reference points.  Alternate label direction
    # (above vs below the marker) based on index to avoid stacking.
    LABEL_KS = {0, 16, 40, 48}
    # offsets: (dx_pts, dy_pts) per k-value
    LABEL_OFFSETS = {
        0:  (-8, 10),   # top-left of the k=0 marker
        16: (0,  -18),  # below the crash dip
        40: (10, 10),   # right-above the floor entry
        48: (-12, 10),  # above-left of the final point
    }
    fwd_labeled = [(t, tm, p["skip_value"]) for t, tm, p in
                   zip(fwd_time, fwd_tm, forward)
                   if t is not None and tm is not None and t > 0]
    for t, tm, k in fwd_labeled:
        if k in LABEL_KS:
            dx, dy = LABEL_OFFSETS.get(k, (6, 8))
            ax.annotate(
                f"k={k}",
                (t, tm),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=8, color="#D62728", fontweight="bold",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                          edgecolor="#D62728", alpha=0.85),
                arrowprops=dict(arrowstyle="->", color="#D62728",
                                lw=0.7, shrinkB=4),
                zorder=10,
            )

    # ── Style ───────────────────────────────────────────────────────────
    ax.set_xlabel("PairFormer Inference Latency (ms)", fontweight="bold")
    ax.set_ylabel("TM-score vs Baseline 4-Iter", fontweight="bold")
    ax.set_title("(b) Structural Accuracy vs Wall-Clock Time", fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.9, edgecolor="gray",
              fontsize=9.5)

    # Format x-axis as integer milliseconds
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"{v:.0f}"))

    # Dynamic y-range
    all_tm = [ftm for _, ftm in valid_fwd] + [itm for _, itm in valid_inv]
    if ref1_tm is not None:
        all_tm.append(ref1_tm)
    if all_tm:
        y_min = max(0.0, min(all_tm) - 0.08)
        ax.set_ylim(y_min, 1.05)


if __name__ == "__main__":
    main()
