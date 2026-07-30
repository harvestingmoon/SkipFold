#!/usr/bin/env python3
"""Algorithm schematic for Warm-Start Recycling (SkipFold).

Generates a compact block-skip diagram showing four recycling iterations
with the active tail highlighted in later iterations.

Output: tests/algo_schematic.pdf, tests/algo_schematic.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS = REPO_ROOT / "tests"
OUT_PDF = TESTS / "algo_schematic.pdf"
OUT_PNG = TESTS / "algo_schematic.png"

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
})

NUM_BLOCKS = 48
SKIP = 40
TAIL = NUM_BLOCKS - SKIP  # 8
ROW_HEIGHT = 0.5
ROW_GAP = 0.35
BLOCK_WIDTH = 0.08
BLOCK_GAP = 0.015
colors = {"active": "#1f77b4", "skipped": "#d3d3d3"}


def main() -> None:
    fig_width = 7.2
    fig_height = 3.0
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.set_xlim(-0.3, NUM_BLOCKS * (BLOCK_WIDTH + BLOCK_GAP) + 0.3)
    ax.set_ylim(-1.5, 4 * (ROW_HEIGHT + ROW_GAP) - ROW_GAP + 0.4)
    ax.set_aspect("equal")
    ax.axis("off")

    for row_idx, label in enumerate(["Iter 0", "Iter 1", "Iter 2", "Iter 3"]):
        y_base = row_idx * (ROW_HEIGHT + ROW_GAP)
        ax.text(-0.25, y_base + ROW_HEIGHT / 2, label, ha="right", va="center",
                fontsize=10, fontweight="bold", fontfamily="serif")

        for blk in range(NUM_BLOCKS):
            x = blk * (BLOCK_WIDTH + BLOCK_GAP)
            active = (row_idx == 0) or (blk >= SKIP)
            color = colors["active"] if active else colors["skipped"]
            rect = mpatches.FancyBboxPatch(
                (x, y_base), BLOCK_WIDTH, ROW_HEIGHT,
                boxstyle="round,pad=0.01", facecolor=color,
                edgecolor="none", linewidth=0,
            )
            ax.add_patch(rect)

    # Skip boundary line
    boundary_x = SKIP * (BLOCK_WIDTH + BLOCK_GAP)
    ax.axvline(boundary_x, ymin=0.02, ymax=0.98, color="black",
               linestyle="--", linewidth=0.8, alpha=0.7)
    ax.annotate(
        "Skip boundary\n($k=40$)", xy=(boundary_x, 3.8), ha="center", va="bottom",
        fontsize=7, fontstyle="italic", color="gray",
        xytext=(boundary_x, 2.6),
        arrowprops=dict(arrowstyle="-", color="gray", lw=0.6),
    )

    # Active blocks annotation
    active_x = (SKIP + TAIL / 2) * (BLOCK_WIDTH + BLOCK_GAP)
    ax.annotate(
        "Active blocks\n(8-block tail)", xy=(active_x, -0.15), ha="center", va="top",
        fontsize=7, color=colors["active"], fontweight="bold",
        xytext=(active_x, -0.7),
        arrowprops=dict(arrowstyle="->", color=colors["active"], lw=0.8),
    )

    # Skipped blocks annotation
    skip_x = (SKIP / 2) * (BLOCK_WIDTH + BLOCK_GAP)
    ax.annotate(
        "Skipped\n(warm-start\nredundant)", xy=(skip_x, -0.15), ha="center", va="top",
        fontsize=7, color="gray",
        xytext=(skip_x, -0.7),
        arrowprops=dict(arrowstyle="->", color="gray", lw=0.8),
    )

    # Recycling arrow
    ax.annotate(
        "", xy=(-0.3, -0.25), xytext=(NUM_BLOCKS * (BLOCK_WIDTH + BLOCK_GAP) + 0.3, -0.25),
        arrowprops=dict(arrowstyle="<->", color="gray", lw=0.8, alpha=0.5),
    )
    ax.text(
        NUM_BLOCKS * (BLOCK_WIDTH + BLOCK_GAP) / 2, -0.95,
        "Recycle pair representation z",
        ha="center", va="top", fontsize=7, color="gray", fontstyle="italic",
    )

    # Legend
    legend_handles = [
        mpatches.Patch(facecolor=colors["active"], label="Active blocks"),
        mpatches.Patch(facecolor=colors["skipped"], label="Skipped (warm-start)"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", framealpha=0.9,
              fontsize=7, borderpad=0.4, handlelength=1.2)

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_PDF, dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved:\n  {OUT_PDF}\n  {OUT_PNG}")


if __name__ == "__main__":
    main()
