#!/usr/bin/env python3
"""
plot_multi_ablation.py — Multi-target block-skip ablation figure.

Reads per-target sweep JSONs and generates a 2×4 small-multiples grid:
  Row 1: S16 (short FM) | S17 (short TBM) | M14 (medium FM) | T0271s6 (calib)
  Row 2: S02 (short TBM) | M01 (long TBM)    | M05 (long FM)    | Summary table

Each mini-panel shows:
  - Forward skip curve (red) with Zone A/B/C backgrounds
  - Inverted skip curve (gray dashed)
  - 1-iteration baseline (blue dotted)
  - 2-iteration baseline (green dashed)

Usage:
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate kernel
    cd /home/ubuntu/openfold-3/openfoldkernels
    python3 tests/plot_multi_ablation.py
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

# Configuration
REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = REPO_ROOT / "tests"
OUTPUT_PLOT = TESTS_DIR / "multi_ablation.pdf"
OUTPUT_PLOT_PNG = TESTS_DIR / "multi_ablation.png"

# Targets in display order (left→right, top→bottom), last panel = summary
PANEL_ORDER = [
    ("S16", "Short FM\n(hard)"),
    ("S17", "Short TBM\n(easy)"),
    ("M14", "Medium FM\n(easy)"),
    ("T0271s6", "Medium FM\n(calibration)"),
    ("S02", "Short TBM\n(hard)"),
    ("M01", "Long TBM"),
    ("M05", "Long FM\n(easy)"),
    None,  # summary panel
]

ZONE_A = (0, 8)
ZONE_B = (8, 28)
ZONE_C = (28, 40)
FLOOR_START = 40

# matplotlib style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.2,
    "grid.linestyle": "--",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_target_results(target_id: str) -> dict | None:
    """Load sweep results for one target."""
    if target_id == "T0271s6":
        path = TESTS_DIR / "sweep_block_skip.json"
    else:
        path = TESTS_DIR / f"sweep_{target_id}.json"
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)

    forward, inverted = [], []
    ref_1iter, ref_2iter = None, None

    for r in data:
        if not r.get("success"):
            continue
        label = r["label"]
        if label == "ref_1iter":
            ref_1iter = r
        elif label == "ref_2iter":
            ref_2iter = r
        elif label.startswith("forward_"):
            forward.append(r)
        elif label.startswith("inverted_"):
            inverted.append(r)

    forward.sort(key=lambda x: x.get("skip_value", 0))
    inverted.sort(key=lambda x: x.get("skip_value", 0))

    return {
        "forward": forward,
        "inverted": inverted,
        "ref_1iter": ref_1iter,
        "ref_2iter": ref_2iter,
    }


def find_zone_boundaries(forward_pts: list[dict]) -> dict:
    """Heuristically find zone boundaries from forward-skip TM data.

    Returns dict with keys: zone_b_onset (first k where TM drops sharply),
    zone_c_onset (first k after crash where TM recovers), floor_converge
    (first k where TM hits floor plateau).
    """
    pts = [(p["skip_value"], p.get("tm_score")) for p in forward_pts
           if p.get("tm_score") is not None]
    pts.sort()

    tms = np.array([t for _, t in pts])
    ks = np.array([k for k, _ in pts])

    zone_b_onset = None
    zone_c_onset = None
    floor_converge = None

    # Zone B onset: first k where TM drops > 0.15 from max
    if len(tms) > 0:
        max_tm = np.max(tms)
        for i in range(len(tms)):
            if max_tm - tms[i] > 0.15:
                zone_b_onset = int(ks[i])
                break

    # Zone C onset: first k after zone_b where TM recovers to > 0.85*max
    if zone_b_onset is not None:
        for i in range(len(tms)):
            if ks[i] > zone_b_onset and tms[i] > 0.85 * max_tm:
                zone_c_onset = int(ks[i])
                break

    # Floor converge: first k >= 40 (or close) where TM stabilizes
    floor_candidates = [(k, t) for k, t in pts if k >= 36]
    if len(floor_candidates) >= 2:
        floor_tms = [t for _, t in floor_candidates[-3:]]
        if max(floor_tms) - min(floor_tms) < 0.03:
            floor_converge = int(floor_candidates[0][0])

    return {
        "zone_b_onset": zone_b_onset,
        "zone_c_onset": zone_c_onset,
        "floor_converge": floor_converge,
    }


def _draw_zone_backgrounds(ax):
    """Draw Zone A/B/C backgrounds and 8-block floor band."""
    ax.axvspan(*ZONE_A, alpha=0.06, color="#2CA02C", zorder=0)
    ax.text(4, 1.02, "A", fontsize=6, color="#2CA02C", ha="center", va="bottom",
            fontweight="bold", transform=ax.get_xaxis_transform())
    ax.axvspan(*ZONE_B, alpha=0.08, color="#D62728", zorder=0)
    ax.text(18, 1.02, "B", fontsize=6, color="#D62728", ha="center", va="bottom",
            fontweight="bold", transform=ax.get_xaxis_transform())
    ax.axvspan(*ZONE_C, alpha=0.06, color="#1F77B4", zorder=0)
    ax.text(34, 1.02, "C", fontsize=6, color="#1F77B4", ha="center", va="bottom",
            fontweight="bold", transform=ax.get_xaxis_transform())
    ax.axvspan(FLOOR_START, 48, alpha=0.08, color="orange", zorder=0)


def _draw_one_panel(ax, results: dict, target_id: str, subtitle: str):
    """Draw a single mini-panel for one target."""
    forward = results["forward"]
    inverted = results["inverted"]
    ref1 = results["ref_1iter"]
    ref2 = results["ref_2iter"]

    # Forward skip curve
    fwd_pts = [(p["skip_value"], p.get("tm_score")) for p in forward
               if p.get("tm_score") is not None]
    if fwd_pts:
        fk, ft = zip(*sorted(fwd_pts))
        ax.plot(fk, ft, "o-", color="#D62728", linewidth=1.5, markersize=4,
                markerfacecolor="#FF6B6B", markeredgewidth=0.5,
                markeredgecolor="#B02020", zorder=5)

    # Inverted skip curve
    inv_pts = [(p["skip_value"], p.get("tm_score")) for p in inverted
               if p.get("tm_score") is not None]
    if inv_pts:
        ik, it = zip(*sorted(inv_pts))
        ax.plot(ik, it, "s--", color="#7F7F7F", linewidth=1.2, markersize=3.5,
                markerfacecolor="white", markeredgewidth=0.8,
                markeredgecolor="#7F7F7F", zorder=4)

    # Reference lines
    if ref1 and ref1.get("tm_score") is not None:
        ax.axhline(y=ref1["tm_score"], color="#1F77B4", linewidth=1.0,
                   linestyle=":", alpha=0.7, zorder=2)
    if ref2 and ref2.get("tm_score") is not None:
        ax.axhline(y=ref2["tm_score"], color="#2CA02C", linewidth=0.8,
                   linestyle="--", alpha=0.5, zorder=2)

    # Zone backgrounds
    _draw_zone_backgrounds(ax)

    # Axis styling
    ax.set_xlim(-1, 52)
    ax.set_ylim(-0.02, 1.08)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(16))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.25))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))

    # Title: target ID + subtitle
    ax.set_title(f"{target_id}\n{subtitle}", fontsize=8.5, fontweight="bold",
                 linespacing=1.2)


def _draw_summary_panel(ax, all_boundaries: dict):
    """Draw summary table comparing zone boundaries across targets."""
    ax.axis("off")

    targets = list(all_boundaries.keys())
    rows = ["Zone B onset", "Zone C onset", "Floor converge"]
    colors = ["#D62728", "#1F77B4", "darkorange"]

    col_width = 0.18
    row_height = 0.18
    start_x = 0.08
    start_y = 0.72

    # Header
    ax.text(start_x + 0.09, start_y + 0.22, "Zone Boundaries Across Targets",
            fontsize=9.5, fontweight="bold", ha="left", va="center",
            transform=ax.transAxes)

    # Column headers
    for j, t in enumerate(targets):
        ax.text(start_x + (j + 1) * col_width, start_y + 0.10, t,
                fontsize=7, fontweight="bold", ha="center", va="center",
                transform=ax.transAxes)

    # Row headers + data
    for i, row in enumerate(rows):
        y = start_y - i * row_height
        ax.text(start_x, y, row, fontsize=7.5, fontweight="bold",
                ha="left", va="center", color=colors[i], transform=ax.transAxes)
        for j, t in enumerate(targets):
            val = all_boundaries[t].get(
                {"Zone B onset": "zone_b_onset",
                 "Zone C onset": "zone_c_onset",
                 "Floor converge": "floor_converge"}[row])
            txt = str(val) if val is not None else "—"
            ax.text(start_x + (j + 1) * col_width, y, txt,
                    fontsize=7.5, ha="center", va="center",
                    transform=ax.transAxes,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="0.95",
                              edgecolor="0.8", alpha=0.7) if val is not None else None)

    # Legend
    ax.text(start_x, 0.12, "Red curve = forward skip    Gray dashed = inverted skip",
            fontsize=6.5, transform=ax.transAxes, color="0.3")
    ax.text(start_x, 0.06, "Blue dotted = 1-iter ref    Green dashed = 2-iter ref",
            fontsize=6.5, transform=ax.transAxes, color="0.3")


def main():
    # Check data availability
    all_targets = [item[0] for item in PANEL_ORDER if item is not None]
    available = {}
    missing = []
    for tid in all_targets:
        r = load_target_results(tid)
        if r and r["forward"]:
            available[tid] = r
        else:
            missing.append(tid)

    if missing:
        print(f"  Missing data for: {missing}")
        print(f"  Run the sweep first (see --help).  Continuing with available targets.")

    if not available:
        print("Error: No target data available.")
        sys.exit(1)

    # Create figure
    # 2×4 grid: 7 target panels + 1 summary panel
    fig, axes = plt.subplots(2, 4, figsize=(18, 10))
    axes = axes.flatten()

    all_boundaries = {}

    for idx, item in enumerate(PANEL_ORDER):
        ax = axes[idx]
        if item is None:
            for tid, res in available.items():
                all_boundaries[tid] = find_zone_boundaries(res["forward"])
            _draw_summary_panel(ax, all_boundaries)
        else:
            tid, subtitle = item
            if tid in available:
                _draw_one_panel(ax, available[tid], tid, subtitle)
            else:
                ax.text(0.5, 0.5, f"{tid}\n(no data)", ha="center", va="center",
                        fontsize=10, color="gray", transform=ax.transAxes)
                ax.set_xlim(-1, 52)
                ax.set_ylim(-0.02, 1.08)

    # Global labels
    fig.text(0.5, 0.01, "Blocks Skipped in Iteration 1 (k)", ha="center",
             fontsize=12, fontweight="bold")
    fig.text(0.005, 0.5, "TM-score", va="center", rotation="vertical",
             fontsize=12, fontweight="bold")

    fig.suptitle(
        "Multi-Target Block-Skip Ablation — Does Zone Stratification Generalize?",
        fontsize=14, fontweight="bold", y=1.01,
    )

    plt.tight_layout(rect=[0.02, 0.04, 1, 0.96])

    # Save
    for fmt, path in [("pdf", OUTPUT_PLOT), ("png", OUTPUT_PLOT_PNG)]:
        fig.savefig(path, format=fmt)
        print(f"  Saved → {path}")

    plt.close()


if __name__ == "__main__":
    main()
