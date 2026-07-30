#!/usr/bin/env python3
"""
compute_multi_pareto.py — Structural Accuracy vs Compute Budget & Wall-Clock Time
                           for all completed mechanistic sweep targets.

Reads all sweep_*.json files (S16, S17, M14, T0271s6, S02, M01, M05) and
produces:
  1. A numerical summary table (printed to stdout + saved as JSON)
  2. A multi-panel Pareto-style figure showing TM-score vs blocks and TM-score vs
     wall-clock time for every target, with forward skip, inverted skip, and
     reference baselines clearly separated.

Usage:
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate kernel
    cd /home/ubuntu/openfold-3/openfoldkernels
    python3 tests/compute_multi_pareto.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# Configuration
REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS = REPO_ROOT / "tests"

TARGETS = [
    ("S16",      "Short FM (hard, 147aa)",    "tests/sweep_S16.json"),
    ("S17",      "Short TBM (easy, 261aa)",   "tests/sweep_S17.json"),
    ("M14",      "Medium FM (easy, 724aa)",   "tests/sweep_M14.json"),
    ("T0271s6",  "Medium FM (calib, 587aa)",  "tests/sweep_block_skip.json"),
    ("S02",      "Short TBM (hard, 147aa)",   "tests/sweep_S02.json"),
    ("M01",      "Long TBM (1210aa)",         "tests/sweep_M01.json"),
    ("M05",      "Long FM (easy, 2549aa)",    "tests/sweep_M05.json"),
]

OUTPUT_PLOT_PDF = TESTS / "multi_pareto.pdf"
OUTPUT_PLOT_PNG = TESTS / "multi_pareto.png"
OUTPUT_SUMMARY_JSON = TESTS / "multi_pareto_summary.json"

# AAAI-friendly matplotlib style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


# Data structures

@dataclass
class ParetoPoint:
    """A single evaluated configuration for one target."""
    label: str
    skip_value: int
    tm_score: float
    effective_blocks: int
    pairformer_time_ms: float
    invert_skip: bool
    is_baseline: bool = False


@dataclass
class TargetSummary:
    """Per-target Pareto analysis results."""
    target: str
    description: str
    forward_pts: list[ParetoPoint] = field(default_factory=list)
    inverted_pts: list[ParetoPoint] = field(default_factory=list)
    baselines: list[ParetoPoint] = field(default_factory=list)

    # Derived metrics
    best_forward_tm: float = 0.0
    best_forward_skip: int = 0
    best_forward_blocks: int = 0
    best_forward_time_ms: float = 0.0
    floor_forward_tm: float = 0.0
    floor_inverted_tm: float = 0.0
    ref_2iter_tm: float = 0.0
    ref_1iter_tm: float = 0.0
    ref_1iter_blocks: int = 0
    ref_1iter_time_ms: float = 0.0

    # Speedup at best forward point vs ref_2iter
    speedup_vs_2iter_blocks: float = 0.0
    speedup_vs_2iter_time: float = 0.0
    delta_tm_vs_2iter: float = 0.0

    # 95%-quality operating point
    best_forward_95_tm: float = 0.0
    best_forward_95_skip: int = 0
    best_forward_95_blocks: int = 0
    best_forward_95_time_ms: float = 0.0


# Data loading

def load_sweep(json_path: Path) -> tuple[str, list[dict]]:
    """Load a sweep JSON file. Returns (target_id, raw_entries)."""
    with open(json_path) as f:
        data = json.load(f)
    # Extract target from first entry
    target = data[0].get("target", "unknown") if data else "unknown"
    return target, data


def parse_entries(target: str, raw: list[dict]) -> TargetSummary:
    """Parse raw sweep entries into a structured TargetSummary."""
    summary = TargetSummary(target=target, description="")

    for r in raw:
        if not r.get("success"):
            continue
        tm = r.get("tm_score")
        blocks = r.get("effective_blocks")
        time_ms = r.get("pairformer_time_ms")
        if tm is None or blocks is None or time_ms is None:
            continue

        label = r.get("label", "")
        skip_val = r.get("skip_value", 0)
        invert = r.get("invert_skip", False)

        if label.startswith("ref_"):
            pt = ParetoPoint(
                label=label, skip_value=skip_val, tm_score=tm,
                effective_blocks=int(blocks),
                pairformer_time_ms=float(time_ms),
                invert_skip=False, is_baseline=True,
            )
            summary.baselines.append(pt)
        elif label.startswith("forward_"):
            pt = ParetoPoint(
                label=label, skip_value=skip_val, tm_score=tm,
                effective_blocks=int(blocks),
                pairformer_time_ms=float(time_ms),
                invert_skip=False, is_baseline=False,
            )
            summary.forward_pts.append(pt)
        elif label.startswith("inverted_"):
            pt = ParetoPoint(
                label=label, skip_value=skip_val, tm_score=tm,
                effective_blocks=int(blocks),
                pairformer_time_ms=float(time_ms),
                invert_skip=True, is_baseline=False,
            )
            summary.inverted_pts.append(pt)

    # Sort
    summary.forward_pts.sort(key=lambda p: p.skip_value)
    summary.inverted_pts.sort(key=lambda p: p.skip_value)

    # Compute derived metrics
    _compute_derived_metrics(summary)

    return summary


def _compute_derived_metrics(s: TargetSummary):
    """Fill in derived per-target metrics."""
    # Baselines
    for b in s.baselines:
        if b.label == "ref_2iter":
            s.ref_2iter_tm = b.tm_score
        elif b.label == "ref_1iter":
            s.ref_1iter_tm = b.tm_score
            s.ref_1iter_blocks = b.effective_blocks
            s.ref_1iter_time_ms = b.pairformer_time_ms

    if not s.forward_pts:
        return

    # Max TM among forward points
    max_tm = max(p.tm_score for p in s.forward_pts)

    # Floor TM (k >= 36 forward average)
    floor_pts = [p for p in s.forward_pts if p.skip_value >= 36]
    if floor_pts:
        s.floor_forward_tm = float(np.mean([p.tm_score for p in floor_pts]))

    # Inverted floor
    if s.inverted_pts:
        floor_inv = [p for p in s.inverted_pts if p.skip_value >= 36]
        if floor_inv:
            s.floor_inverted_tm = float(np.mean([p.tm_score for p in floor_inv]))

    # ── Best operating point: highest TM among forward points with k >= 4 ─
    #    (exclude k=0 which is equivalent to ref_2iter, to find genuine
    #     skip-based operating points that save compute)
    nontrivial = [p for p in s.forward_pts if p.skip_value >= 4]
    if nontrivial:
        best_nt = max(nontrivial, key=lambda p: p.tm_score)
        s.best_forward_tm = best_nt.tm_score
        s.best_forward_skip = best_nt.skip_value
        s.best_forward_blocks = best_nt.effective_blocks
        s.best_forward_time_ms = best_nt.pairformer_time_ms
    else:
        # Fallback to k=0
        best = max(s.forward_pts, key=lambda p: p.tm_score)
        s.best_forward_tm = best.tm_score
        s.best_forward_skip = best.skip_value
        s.best_forward_blocks = best.effective_blocks
        s.best_forward_time_ms = best.pairformer_time_ms

    # 95%-quality operating point: minimum blocks achieving >= 0.95 * max_tm
    quality_threshold = 0.95 * max_tm
    candidates_95 = sorted(
        [p for p in s.forward_pts if p.tm_score >= quality_threshold],
        key=lambda p: p.effective_blocks,
    )
    s.best_forward_95_tm = 0.0
    s.best_forward_95_skip = 0
    s.best_forward_95_blocks = 0
    s.best_forward_95_time_ms = 0.0
    if candidates_95:
        best95 = candidates_95[0]  # smallest effective_blocks at >= 95% quality
        s.best_forward_95_tm = best95.tm_score
        s.best_forward_95_skip = best95.skip_value
        s.best_forward_95_blocks = best95.effective_blocks
        s.best_forward_95_time_ms = best95.pairformer_time_ms

    # Speedup & delta vs ref_2iter at best nontrivial operating point
    if s.ref_2iter_tm > 0 and s.best_forward_blocks > 0:
        ref2_blocks = 108
        ref2_time = 0.0
        for b in s.baselines:
            if b.label == "ref_2iter":
                ref2_time = b.pairformer_time_ms
                ref2_blocks = b.effective_blocks
                break

        s.speedup_vs_2iter_blocks = (ref2_blocks - s.best_forward_blocks) / ref2_blocks * 100
        if ref2_time > 0:
            s.speedup_vs_2iter_time = (ref2_time - s.best_forward_time_ms) / ref2_time * 100
        s.delta_tm_vs_2iter = s.best_forward_tm - s.ref_2iter_tm


# Pareto frontier computation

def compute_pareto_front(
    points: list[ParetoPoint],
    x_key: str,
    maximize_y: bool = True,
) -> tuple[list[float], list[float]]:
    """Compute Pareto-optimal points (maximize y, minimize x for blocks/time)."""
    if not points:
        return [], []

    # Sort by x ascending
    sorted_pts = sorted(points, key=lambda p: getattr(p, x_key))

    pareto_x, pareto_y = [], []
    best_y = -float("inf")

    for p in sorted_pts:
        y = p.tm_score if maximize_y else -p.tm_score
        if y > best_y:
            best_y = y
            pareto_x.append(getattr(p, x_key))
            pareto_y.append(p.tm_score)

    return pareto_x, pareto_y


# Summary table output

def print_summary_table(summaries: list[TargetSummary]):
    """Print a formatted summary table to stdout."""
    header = (
        f"{'Target':>10s}  {'Ref2it TM':>9s}  "
        f"{'Best(k>0)':>10s}  {'Best k':>7s}  {'BestBlk':>7s}  "
        f"{'95%TM':>7s}  {'95% k':>6s}  {'95%Blk':>7s}  "
        f"{'ΔTM':>8s}  {'BlkSav':>6s}  {'TimSav':>6s}  {'FwdFlr':>7s}"
    )
    sep = "-" * len(header)

    print("\n" + "=" * len(header))
    print("  Multi-Target Pareto Analysis — Forward-Skip Operating Points")
    print("  'Best(k>0)' = highest TM among forward skips with k>=4 (nontrivial)")
    print("  '95%'       = first forward skip achieving >=95% of per-target max TM")
    print("=" * len(header))
    print(header)
    print(sep)

    for s in summaries:
        line = (
            f"{s.target:>10s}  {s.ref_2iter_tm:>9.4f}  "
            f"{s.best_forward_tm:>10.4f}  {s.best_forward_skip:>7d}  "
            f"{s.best_forward_blocks:>7d}  "
            f"{s.best_forward_95_tm:>7.4f}  {s.best_forward_95_skip:>6d}  "
            f"{s.best_forward_95_blocks:>7d}  "
            f"{s.delta_tm_vs_2iter:>+8.4f}  {s.speedup_vs_2iter_blocks:>5.1f}%  "
            f"{s.speedup_vs_2iter_time:>5.1f}%  {s.floor_forward_tm:>7.4f}"
        )
        print(line)

    print(sep)
    print()


def print_full_table(summaries: list[TargetSummary]):
    """Print a detailed per-skip-value table for each target."""
    for s in summaries:
        print(f"\n{'='*90}")
        print(f"  Target: {s.target} — {s.description}")
        print(f"  Ref 1-iter: TM={s.ref_1iter_tm:.4f}, blocks={s.ref_1iter_blocks}, time={s.ref_1iter_time_ms:.1f}ms")
        print(f"  Ref 2-iter: TM={s.ref_2iter_tm:.4f}")
        print(f"{'='*90}")
        header = (
            f"{'Skip k':>7s}  {'Fwd TM':>8s}  {'Fwd Blks':>8s}  {'Fwd Time':>9s}  "
            f"{'Inv TM':>8s}  {'Inv Blks':>8s}  {'Inv Time':>9s}  "
            f"{'Δ(Fwd-Inv)':>10s}"
        )
        print(header)
        print("-" * len(header))

        # Build lookup by skip_value
        fwd_map = {p.skip_value: p for p in s.forward_pts}
        inv_map = {p.skip_value: p for p in s.inverted_pts}
        all_skips = sorted(set(list(fwd_map.keys()) + list(inv_map.keys())))

        for k in all_skips:
            fp = fwd_map.get(k)
            ip = inv_map.get(k)
            fwd_tm = f"{fp.tm_score:.4f}" if fp else "     —"
            fwd_bl = f"{fp.effective_blocks:>4d}" if fp else "    —"
            fwd_ti = f"{fp.pairformer_time_ms:>7.1f}" if fp else "      —"
            inv_tm = f"{ip.tm_score:.4f}" if ip else "     —"
            inv_bl = f"{ip.effective_blocks:>4d}" if ip else "    —"
            inv_ti = f"{ip.pairformer_time_ms:>7.1f}" if ip else "      —"
            delta = ""
            if fp and ip:
                delta = f"{fp.tm_score - ip.tm_score:>+10.4f}"
            print(f"{k:>7d}  {fwd_tm:>8s}  {fwd_bl:>8s}  {fwd_ti:>9s}  "
                  f"{inv_tm:>8s}  {inv_bl:>8s}  {inv_ti:>9s}  {delta:>10s}")
        print()


def export_summary_json(summaries: list[TargetSummary], path: Path):
    """Export structured summary data to JSON."""
    out = []
    for s in summaries:
        # Collect all forward/inverted points
        fwd_pts = []
        for p in s.forward_pts:
            fwd_pts.append({
                "skip_value": p.skip_value,
                "tm_score": round(p.tm_score, 6),
                "effective_blocks": p.effective_blocks,
                "pairformer_time_ms": round(p.pairformer_time_ms, 2),
            })
        inv_pts = []
        for p in s.inverted_pts:
            inv_pts.append({
                "skip_value": p.skip_value,
                "tm_score": round(p.tm_score, 6),
                "effective_blocks": p.effective_blocks,
                "pairformer_time_ms": round(p.pairformer_time_ms, 2),
            })

        out.append({
            "target": s.target,
            "description": s.description,
            "ref_1iter": {"tm_score": round(s.ref_1iter_tm, 6), "blocks": s.ref_1iter_blocks, "time_ms": round(s.ref_1iter_time_ms, 2)},
            "ref_2iter": {"tm_score": round(s.ref_2iter_tm, 6)},
            "best_forward_nontrivial": {
                "tm_score": round(s.best_forward_tm, 6),
                "skip_value": s.best_forward_skip,
                "blocks": s.best_forward_blocks,
                "time_ms": round(s.best_forward_time_ms, 2),
                "delta_tm_vs_2iter": round(s.delta_tm_vs_2iter, 6),
                "speedup_blocks_pct": round(s.speedup_vs_2iter_blocks, 2),
                "speedup_time_pct": round(s.speedup_vs_2iter_time, 2),
            },
            "best_forward_95pct_quality": {
                "tm_score": round(s.best_forward_95_tm, 6),
                "skip_value": s.best_forward_95_skip,
                "blocks": s.best_forward_95_blocks,
                "time_ms": round(s.best_forward_95_time_ms, 2),
            },
            "floor_forward_tm": round(s.floor_forward_tm, 6),
            "floor_inverted_tm": round(s.floor_inverted_tm, 6),
            "forward_points": fwd_pts,
            "inverted_points": inv_pts,
        })

    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  Summary JSON → {path}")


# Multi-target Pareto plot

def plot_multi_pareto(summaries: list[TargetSummary], output_paths: list[Path]):
    """Generate a multi-panel Pareto figure:
       - Left column: TM-score vs effective blocks per target
       - Right column: TM-score vs wall-clock time per target
    """
    n = len(summaries)
    ncols = 2
    nrows = (n + 1) // 1  # all in one column pair? No, let's do 4 rows x 4 cols or similar

    # Layout: 4 rows × 4 columns (blocks/cols alternated per target)
    # For 7 targets: 4 rows × 4 cols = 16 panels, we use 14 (7×2)
    nrows = 4
    ncols = 4
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 22))
    axes = axes.flatten()

    colors = {
        "forward": "#D62728",
        "inverted": "#7F7F7F",
        "baseline": "#1F77B4",
        "best": "#FFD700",
        "pareto": "#000000",
    }

    for i, s in enumerate(summaries):
        ax_blk = axes[2 * i]       # blocks panel
        ax_tim = axes[2 * i + 1]   # time panel

        _plot_one_target_pareto(ax_blk, s, "blocks", f"{s.target}: TM vs Compute Budget", colors)
        _plot_one_target_pareto(ax_tim, s, "time", f"{s.target}: TM vs Wall-Clock Time", colors)

    # Hide unused axes
    for j in range(2 * n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(
        "Multi-Target Pareto Analysis: Forward Skip vs Inverted Skip\n"
        "Left: Accuracy vs Compute Budget (effective blocks)  |  Right: Accuracy vs Wall-Clock Time (ms)",
        fontsize=14, fontweight="bold", y=1.01,
    )

    plt.tight_layout()
    for fmt, path in [("pdf", output_paths[0]), ("png", output_paths[1])]:
        fig.savefig(path, format=fmt)
        print(f"  Saved → {path}")
    plt.close()


def _plot_one_target_pareto(
    ax, s: TargetSummary, mode: str, title: str, colors: dict,
):
    """Plot one target panel (either blocks or time mode)."""
    if mode == "blocks":
        x_key = "effective_blocks"
        x_label = "Effective PairFormer Blocks"
    else:
        x_key = "pairformer_time_ms"
        x_label = "PairFormer Latency (ms)"

    # Inverted skip
    inv_x = [getattr(p, x_key) for p in s.inverted_pts]
    inv_y = [p.tm_score for p in s.inverted_pts]
    if inv_x:
        ax.plot(inv_x, inv_y, "s-", color=colors["inverted"], linewidth=1.2,
                markersize=5, markerfacecolor="white", markeredgewidth=1.0,
                label="Inverted skip", zorder=1, alpha=0.8)

    # Forward skip
    fwd_x = [getattr(p, x_key) for p in s.forward_pts]
    fwd_y = [p.tm_score for p in s.forward_pts]
    if fwd_x:
        ax.plot(fwd_x, fwd_y, "D-", color=colors["forward"], linewidth=1.8,
                markersize=6, markerfacecolor="#FF6B6B", markeredgewidth=1.0,
                label="Forward skip", zorder=3)

        # Highlight best forward point
        best = max(s.forward_pts, key=lambda p: p.tm_score)
        ax.scatter([getattr(best, x_key)], [best.tm_score],
                   s=100, c=colors["best"], marker="*", edgecolors="black",
                   linewidths=1.0, zorder=5, label=f"Best (k={best.skip_value})")

    # Baselines
    for b in s.baselines:
        ax.axhline(y=b.tm_score, color=colors["baseline"], linestyle="--",
                   linewidth=0.8, alpha=0.6)
        if mode == "blocks":
            ax.annotate(
                b.label.replace("ref_", ""),
                (ax.get_xlim()[1] * 0.98, b.tm_score),
                textcoords="data", fontsize=6, color=colors["baseline"],
                ha="right", va="bottom", alpha=0.8,
            )

    # Pareto frontier for forward points
    pareto_x, pareto_y = compute_pareto_front(s.forward_pts, x_key)
    if len(pareto_x) > 1:
        ax.plot(pareto_x, pareto_y, "--", color=colors["pareto"],
                linewidth=0.8, alpha=0.4, zorder=0)

    # Styling
    ax.set_title(title, fontweight="bold", fontsize=9)
    ax.set_xlabel(x_label, fontsize=8)
    ax.set_ylabel("TM-score", fontsize=8)
    ax.legend(loc="lower right", fontsize=6, framealpha=0.8)

    # Y limits
    all_y = fwd_y + inv_y + [b.tm_score for b in s.baselines]
    y_min = max(0.0, min(all_y) - 0.05) if all_y else 0.0
    y_max = min(1.02, max(all_y) + 0.02) if all_y else 1.02
    ax.set_ylim(y_min, y_max)

    if mode == "blocks":
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v)}"))
    else:
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}"))


# Main

def main():
    summaries: list[TargetSummary] = []

    for target_id, description, json_relpath in TARGETS:
        json_path = REPO_ROOT / json_relpath
        if not json_path.exists():
            print(f"  [WARN] Missing: {json_path} — skipping {target_id}")
            continue

        _, raw = load_sweep(json_path)
        s = parse_entries(target_id, raw)
        s.description = description
        summaries.append(s)
        print(f"  Loaded {target_id}: {len(s.forward_pts)} fwd, "
              f"{len(s.inverted_pts)} inv, {len(s.baselines)} baselines")

    if not summaries:
        print("Error: No sweep data loaded.")
        sys.exit(1)

    # Output 1: Summary table
    print_summary_table(summaries)

    # Output 2: Detailed per-skip-value table
    print_full_table(summaries)

    # Output 3: JSON export
    export_summary_json(summaries, OUTPUT_SUMMARY_JSON)

    # Output 4: Multi-panel Pareto plot
    print()
    print("  Generating multi-target Pareto plots ...")
    plot_multi_pareto(summaries, [OUTPUT_PLOT_PDF, OUTPUT_PLOT_PNG])

    print("\n  Done.")


if __name__ == "__main__":
    main()
