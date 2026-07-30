#!/usr/bin/env python3
"""Mechanistic interpretability figure for SkipFold.

Two-panel figure:
  Panel A: Conceptual block-role diagram (zones A/B/C).
  Panel B: Simplified forward vs inverted TM-score for T0271s6 from
           the sweep data, with zone boundaries marked.

Output: tests/mechanism_figure.pdf, tests/mechanism_figure.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS = REPO_ROOT / "tests"
SWEEP_JSON = TESTS / "sweep_block_skip.json"
OUT_PDF = TESTS / "mechanism_figure.pdf"
OUT_PNG = TESTS / "mechanism_figure.png"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "text.usetex": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

ZONES = [
    (0, 7, "#2ca02c", "A: Input distribution\n/ coarse routing"),
    (8, 27, "#d62728", "B: Feature-sensitive\n(unstable under skip)"),
    (28, 47, "#1f77b4", "C: Late-tail refinement\n(essential)"),
]


def load_t0271_data() -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    with open(SWEEP_JSON) as f:
        data = json.load(f)

    forward_pts: dict[str, list[float]] = {"k": [], "tm": []}
    inverted_pts: dict[str, list[float]] = {"k": [], "tm": []}

    for entry in data:
        if not entry.get("success"):
            continue
        tm = entry.get("tm_score")
        if tm is None:
            continue
        label = entry.get("label", "")
        k = entry.get("skip_value", 0)
        if label.startswith("forward_"):
            forward_pts["k"].append(k)
            forward_pts["tm"].append(tm)
        elif label.startswith("inverted_"):
            inverted_pts["k"].append(k)
            inverted_pts["tm"].append(tm)

    return forward_pts, inverted_pts


def draw_panel_a(ax: plt.Axes) -> None:
    """Draw conceptual block-role diagram with zones."""
    NUM_BLOCKS = 48
    block_w = 0.07
    gap = 0.01
    y_mid = 0.5
    height = 0.2

    zone_colors = [z[2] for z in ZONES]

    # Draw blocks with zone colors
    for blk in range(NUM_BLOCKS):
        x = blk * (block_w + gap)
        # Find which zone
        for start, end, color, _label in ZONES:
            if start <= blk <= end:
                face = color
                break
        else:
            face = "#cccccc"
        rect = mpatches.FancyBboxPatch(
            (x, y_mid - height / 2), block_w, height,
            boxstyle="round,pad=0.005", facecolor=face,
            edgecolor="none", linewidth=0,
        )
        ax.add_patch(rect)

    # Zone labels above
    for start, end, color, label in ZONES:
        cx = (start + end) / 2 * (block_w + gap)
        ax.annotate(
            label, xy=(cx, y_mid + height / 2), ha="center", va="bottom",
            fontsize=6.5, color=color, fontweight="bold",
            xytext=(cx, y_mid + height / 2 + 0.12),
            arrowprops=dict(arrowstyle="-", color=color, lw=0.5, alpha=0.6),
        )

    # Zone boundary lines
    for _, k, _, _ in ZONES[:-1]:
        x = (k + 0.5) * (block_w + gap)
        ax.axvline(x, ymin=0.15, ymax=0.75, color="black",
                   linestyle="--", linewidth=0.5, alpha=0.5)

    # Forward skip arrow
    ax.annotate(
        "", xy=(0.25, 0.15), xytext=(0.6, 0.15),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
    )
    ax.text(0.425, 0.06, "Forward skip (keep tail, drop early)",
            ha="center", fontsize=6.5, color="#d62728", fontstyle="italic",
            transform=ax.transAxes)

    # Inverted skip arrow
    ax.annotate(
        "", xy=(0.75, 0.15), xytext=(0.4, 0.15),
        arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.2),
    )
    ax.text(0.575, 0.01, "Inverted skip (keep head, drop tail)",
            ha="center", fontsize=6.5, color="#9467bd", fontstyle="italic",
            transform=ax.transAxes)

    ax.set_xlim(-0.1, NUM_BLOCKS * (block_w + gap))
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(a) Conceptual block-role diagram", fontsize=9, fontweight="bold",
                 loc="left", pad=2)


def draw_panel_b(ax: plt.Axes, fwd: dict[str, list[float]], inv: dict[str, list[float]]) -> None:
    """Draw forward vs inverted TM-score for T0271s6."""
    # Sort by k
    f_idx = np.argsort(fwd["k"])
    i_idx = np.argsort(inv["k"])
    f_k = np.array(fwd["k"])[f_idx]
    f_tm = np.array(fwd["tm"])[f_idx]
    i_k = np.array(inv["k"])[i_idx]
    i_tm = np.array(inv["tm"])[i_idx]

    ax.plot(f_k, f_tm, "o-", color="#d62728", markersize=3, linewidth=1.0,
            label="Forward skip", zorder=5)
    ax.plot(i_k, i_tm, "s-", color="#9467bd", markersize=3, linewidth=1.0,
            label="Inverted skip", zorder=4)

    # Zone boundary lines
    for _, k, _, _ in ZONES[:-1]:
        if k == 7:
            ax.axvline(8, color="black", linestyle="--", linewidth=0.5, alpha=0.4, zorder=1)
        elif k == 27:
            ax.axvline(28, color="black", linestyle="--", linewidth=0.5, alpha=0.4, zorder=1)

    # Best forward point
    best_idx = np.argmax(f_tm[4:]) + 4  # skip k=0
    ax.scatter([f_k[best_idx]], [f_tm[best_idx]], marker="*", color="gold",
               s=80, edgecolors="black", linewidths=0.5, zorder=10,
               label=f"Best fwd (k={int(f_k[best_idx])}, TM={f_tm[best_idx]:.3f})")

    # Annotations
    ax.annotate(
        "Forward dominates", xy=(40, 0.9), ha="center", fontsize=7,
        color="#d62728", fontweight="bold", fontstyle="italic",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7, edgecolor="none"),
    )

    ax.set_xlabel("Blocks skipped (k)")
    ax.set_ylabel("TM-score vs ref-2iter")
    ax.set_xlim(-1, 50)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=6.5, loc="lower left", framealpha=0.9)
    ax.set_title("(b) T0271s6 — Forward vs inverted skip TM-score",
                 fontsize=9, fontweight="bold", loc="left", pad=2)


def main() -> None:
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(8.0, 3.2),
        gridspec_kw={"width_ratios": [1.1, 1.0]},
    )

    draw_panel_a(ax_a)

    try:
        fwd, inv = load_t0271_data()
        draw_panel_b(ax_b, fwd, inv)
    except Exception as exc:
        print(f"[warn] Could not load T0271s6 data ({exc}); panel B will be empty.")
        ax_b.text(0.5, 0.5, f"(data unavailable: {exc})", ha="center", va="center",
                  fontsize=8, transform=ax_b.transAxes)
        ax_b.set_title("(b) (placeholder)", fontsize=9, fontweight="bold", loc="left")

    fig.tight_layout(pad=1.0)
    fig.savefig(OUT_PDF, dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved:\n  {OUT_PDF}\n  {OUT_PNG}")


if __name__ == "__main__":
    main()
