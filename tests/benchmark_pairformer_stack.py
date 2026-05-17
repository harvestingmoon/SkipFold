#!/usr/bin/env python3
"""Synthetic 48-layer PairFormer stack benchmark.

This benchmark is intended to showcase end-to-end PairFormer stack speedups
for exact kernels. It measures four variants:

  - baseline
  - fa4
  - fa4_cueq
  - fa4_cueq_graph

Each variant runs in a fresh subprocess so monkey-patching done by
patch_pairblock does not leak between variants.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
KERNELS_DIR = SCRIPT_DIR.parent
REPO_DIR = KERNELS_DIR.parent

for _path in (KERNELS_DIR / "main_kernels", KERNELS_DIR, REPO_DIR):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)


VARIANTS = {
    "baseline": {
        "label": "Baseline",
        "use_patch": False,
        "use_fa4": False,
        "use_cueq": False,
        "use_graph": False,
    },
    "fa4": {
        "label": "+ FA4",
        "use_patch": True,
        "use_fa4": True,
        "use_cueq": False,
        "use_graph": False,
    },
    "fa4_cueq": {
        "label": "+ FA4 + cuEquivariance",
        "use_patch": True,
        "use_fa4": True,
        "use_cueq": True,
        "use_graph": False,
    },
    "fa4_cueq_graph": {
        "label": "+ FA4 + cuEquivariance + GraphBucket",
        "use_patch": True,
        "use_fa4": True,
        "use_cueq": True,
        "use_graph": True,
        "graph_mode": "per-block",
    },
    "fa4_cueq_superblock": {
        "label": "+ FA4 + cuEquivariance + SuperblockGraph",
        "use_patch": True,
        "use_fa4": True,
        "use_cueq": True,
        "use_graph": True,
        "graph_mode": "superblock",
    },
}


def _parse_csv_ints(csv_text: str) -> list[int]:
    return [int(part.strip()) for part in csv_text.split(",") if part.strip()]


def _parse_variants(csv_text: str) -> list[str]:
    variants = [part.strip() for part in csv_text.split(",") if part.strip()]
    unknown = [name for name in variants if name not in VARIANTS]
    if unknown:
        raise ValueError(f"Unknown variants: {', '.join(unknown)}")
    return variants


def _worker_cmd(args: argparse.Namespace, variant: str, seq_len: int) -> list[str]:
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--variant",
        variant,
        "--seq-len",
        str(seq_len),
        "--batch",
        str(args.batch),
        "--iters",
        str(args.iters),
        "--c-s",
        str(args.c_s),
        "--c-z",
        str(args.c_z),
        "--c-hidden-pair-bias",
        str(args.c_hidden_pair_bias),
        "--no-heads-pair-bias",
        str(args.no_heads_pair_bias),
        "--c-hidden-mul",
        str(args.c_hidden_mul),
        "--c-hidden-pair-att",
        str(args.c_hidden_pair_att),
        "--no-heads-pair",
        str(args.no_heads_pair),
        "--no-blocks",
        str(args.no_blocks),
        "--transition-type",
        args.transition_type,
        "--transition-n",
        str(args.transition_n),
        "--pair-dropout",
        str(args.pair_dropout),
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--amortize-over",
        str(args.amortize_over),
        "--graph-min-tokens",
        str(args.graph_min_tokens),
        "--graph-max-tokens",
        str(args.graph_max_tokens),
        "--graph-mode",
        args.graph_mode,
        "--superblock-size",
        str(args.superblock_size),
    ]


def _run_worker(args: argparse.Namespace, variant: str, seq_len: int) -> dict:
    cmd = _worker_cmd(args, variant, seq_len)
    env = dict()
    env.update(**__import__("os").environ)
    proc = subprocess.run(
        cmd,
        cwd=str(SCRIPT_DIR),
        text=True,
        capture_output=True,
        env=env,
    )
    if proc.returncode != 0:
        error_text = f"{proc.stdout}\n{proc.stderr}".lower()
        status = "oom" if (
            "outofmemoryerror" in error_text
            or "cuda out of memory" in error_text
            or "cublas_status_alloc_failed" in error_text
        ) else "failed"
        payload = {
            "variant": variant,
            "label": VARIANTS[variant]["label"],
            "seq_len": seq_len,
            "cold_ms": None,
            "hot_ms": None,
            "amortized_ms": None,
            "peak_memory_mb": None,
            "graph_requested": bool(VARIANTS[variant].get("use_graph", False)),
            "graph_expected_active": None,
            "graph_mode": VARIANTS[variant].get("graph_mode", "per-block"),
            "graph_min_tokens": None,
            "graph_max_tokens": None,
            "has_nan": False,
            "status": status,
            "error_message": (proc.stderr or proc.stdout).strip(),
            "worker_stdout": proc.stdout if args.show_worker_logs else "",
            "worker_stderr": proc.stderr if args.show_worker_logs else "",
        }
        if args.fail_fast:
            raise RuntimeError(
                f"worker failed for variant={variant} N={seq_len}\n"
                f"stdout:\n{proc.stdout}\n\nstderr:\n{proc.stderr}"
            )
        return payload

    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            payload = json.loads(line.split("RESULT_JSON:", 1)[1])
    if payload is None:
        raise RuntimeError(
            f"worker produced no RESULT_JSON for variant={variant} N={seq_len}\n"
            f"stdout:\n{proc.stdout}\n\nstderr:\n{proc.stderr}"
        )

    payload["worker_stdout"] = proc.stdout if args.show_worker_logs else ""
    payload["worker_stderr"] = proc.stderr if args.show_worker_logs else ""
    payload.setdefault("status", "ok")
    return payload


def _format_speedup(baseline_ms: float | None, candidate_ms: float | None) -> str:
    if not baseline_ms or not candidate_ms:
        return "N/A"
    return f"{baseline_ms / candidate_ms:.2f}x"


def _display_label(row: dict) -> str:
    label = row["label"]
    if row.get("graph_requested"):
        graph_state = row.get("graph_expected_active")
        if graph_state is True:
            return f"{label} [graph active]"
        if graph_state is False:
            return f"{label} [graph fallback]"
        return f"{label} [graph requested]"
    return label


def _display_ms(value: float | None, status: str) -> str:
    if value is None:
        return "OOM" if status == "oom" else ("FAIL" if status != "ok" else "N/A")
    return f"{value:.2f}"


def _display_mem(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.1f}"


def _summary_cell(baseline_hot: float | None, row: dict | None) -> str:
    if row is None:
        return "N/A"
    status = row.get("status", "ok")
    if status != "ok":
        return "OOM" if status == "oom" else "FAIL"
    return _format_speedup(baseline_hot, row.get("hot_ms"))


def _print_summary_for_n(seq_len: int, rows: list[dict]) -> None:
    print()
    print("=" * 104)
    print(f"N = {seq_len}  |  48-layer PairFormer stack")
    print("=" * 104)
    print(
        f"{'Variant':<38} {'Cold (ms)':>12} {'Hot (ms)':>12} "
        f"{'Amortized':>12} {'Hot Speedup':>12} {'Peak Mem (MB)':>15}"
    )
    print("-" * 104)
    baseline_hot = next(
        (row["hot_ms"] for row in rows if row["variant"] == "baseline" and row.get("status", "ok") == "ok"),
        None,
    )
    for row in rows:
        status = row.get("status", "ok")
        print(
            f"{_display_label(row):<38} "
            f"{_display_ms(row.get('cold_ms'), status):>12} "
            f"{_display_ms(row.get('hot_ms'), status):>12} "
            f"{_display_ms(row.get('amortized_ms'), status):>12} "
            f"{_summary_cell(baseline_hot, row):>12} "
            f"{_display_mem(row.get('peak_memory_mb')):>15}"
        )

    graph_rows = [row for row in rows if row["graph_requested"]]
    if graph_rows:
        graph_row = graph_rows[0]
        graph_state = graph_row.get("graph_expected_active")
        graph_mode_label = graph_row.get("graph_mode", "per-block")
        if graph_state is True:
            state = f"active ({graph_mode_label})"
        elif graph_state is False:
            state = f"fallback ({graph_mode_label})"
        else:
            state = graph_row.get("status", "requested")
        print("-" * 104)
        if graph_row.get("graph_min_tokens") is not None and graph_row.get("graph_max_tokens") is not None:
            print(
                f"Graph status: requested, {state} for N={seq_len} "
                f"(active range {graph_row['graph_min_tokens']}..{graph_row['graph_max_tokens']})"
            )
        else:
            print(f"Graph status: requested, {state} for N={seq_len}")


def main_driver(args: argparse.Namespace) -> None:
    seq_lengths = _parse_csv_ints(args.seq_lengths)
    variants = _parse_variants(args.variants)

    print()
    print("=" * 104)
    print("48-Layer PairFormer Stack Benchmark")
    print("=" * 104)
    print(
        f"N: {args.seq_lengths}  batch: {args.batch}  blocks: {args.no_blocks}  "
        f"dtype: {args.dtype}  hot iters: {args.iters}  amortize-over: {args.amortize_over}"
    )
    print(f"Graph mode: {args.graph_mode}  range: {args.graph_min_tokens}..{args.graph_max_tokens}  "
          f"superblock_size: {args.superblock_size}")
    print(f"Variants: {', '.join(variants)}")
    print()

    all_rows: dict[int, list[dict]] = {}
    for seq_len in seq_lengths:
        rows = []
        for variant in variants:
            result = _run_worker(args, variant, seq_len)
            rows.append(result)
        all_rows[seq_len] = rows
        _print_summary_for_n(seq_len, rows)

    print()
    print("=" * 104)
    print("Final Summary: Hot Speedup vs Baseline")
    print("=" * 104)
    print(f"{'N':<8} {'FA4':>10} {'FA4+CUEQ':>12} {'FA4+CUEQ+Graph':>18}")
    print("-" * 104)
    for seq_len in seq_lengths:
        rows = {row["variant"]: row for row in all_rows[seq_len]}
        base_hot = rows.get("baseline", {}).get("hot_ms")
        print(
            f"{seq_len:<8} "
            f"{_summary_cell(base_hot, rows.get('fa4')):>10} "
            f"{_summary_cell(base_hot, rows.get('fa4_cueq')):>12} "
            f"{_summary_cell(base_hot, rows.get('fa4_cueq_graph')):>18}"
        )


def _time_forward(stack, s, z, single_mask, pair_mask) -> tuple[float, bool]:
    import torch

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    s_out, z_out = stack(s, z, single_mask, pair_mask)
    end.record()
    torch.cuda.synchronize()
    has_nan = bool(torch.isnan(s_out).any().item() or torch.isnan(z_out).any().item())
    return start.elapsed_time(end), has_nan


def main_worker(args: argparse.Namespace) -> None:
    import torch

    variant = VARIANTS[args.variant]
    torch.manual_seed(0)

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[args.dtype]

    if variant["use_patch"]:
        import patch_pairblock

        # Determine graph mode: variant setting takes priority over CLI default
        _gm = variant.get("graph_mode", args.graph_mode)
        patch_pairblock.apply(
            use_fa4=variant["use_fa4"],
            use_count_hodlr=False,
            use_nystrom=False,
            use_sad_hodlr=False,
            use_fp8_transition=False,
            use_graph_buckets=variant["use_graph"],
            graph_bucket_sizes=(args.seq_len,),
            graph_min_tokens=args.graph_min_tokens,
            graph_max_tokens=args.graph_max_tokens,
            graph_mode=_gm,
            superblock_size=args.superblock_size,
            use_cueq=variant["use_cueq"],
        )

        from openfold3.core.model.latent.pairformer import PairFormerStack

        stack = PairFormerStack(
            c_s=args.c_s,
            c_z=args.c_z,
            c_hidden_pair_bias=args.c_hidden_pair_bias,
            no_heads_pair_bias=args.no_heads_pair_bias,
            c_hidden_mul=args.c_hidden_mul,
            c_hidden_pair_att=args.c_hidden_pair_att,
            no_heads_pair=args.no_heads_pair,
            no_blocks=args.no_blocks,
            transition_type=args.transition_type,
            transition_n=args.transition_n,
            pair_dropout=args.pair_dropout,
            fuse_projection_weights=False,
            blocks_per_ckpt=None,
            inf=1e9,
            use_reentrant=False,
            clear_cache_between_blocks=False,
            tune_chunk_size=False,
        ).to(args.device).eval()

        if variant["use_cueq"]:
            patch_pairblock.upgrade_tmu(stack)

        graph_min = getattr(patch_pairblock, "_GRAPH_MIN_TOKENS", 0)
        graph_max = getattr(patch_pairblock, "_GRAPH_MAX_TOKENS", -1)
        graph_mode_actual = getattr(patch_pairblock, "_GRAPH_MODE", "none")
    else:
        from openfold3.core.model.latent.pairformer import PairFormerStack

        stack = PairFormerStack(
            c_s=args.c_s,
            c_z=args.c_z,
            c_hidden_pair_bias=args.c_hidden_pair_bias,
            no_heads_pair_bias=args.no_heads_pair_bias,
            c_hidden_mul=args.c_hidden_mul,
            c_hidden_pair_att=args.c_hidden_pair_att,
            no_heads_pair=args.no_heads_pair,
            no_blocks=args.no_blocks,
            transition_type=args.transition_type,
            transition_n=args.transition_n,
            pair_dropout=args.pair_dropout,
            fuse_projection_weights=False,
            blocks_per_ckpt=None,
            inf=1e9,
            use_reentrant=False,
            clear_cache_between_blocks=False,
            tune_chunk_size=False,
        ).to(args.device).eval()
        graph_min = 0
        graph_max = -1
        graph_mode_actual = "none"

    s = torch.randn(args.batch, args.seq_len, args.c_s, device=args.device, dtype=dtype) * 0.1
    z = torch.randn(args.batch, args.seq_len, args.seq_len, args.c_z, device=args.device, dtype=dtype) * 0.1
    single_mask = torch.ones(args.batch, args.seq_len, device=args.device, dtype=dtype)
    pair_mask = torch.ones(args.batch, args.seq_len, args.seq_len, device=args.device, dtype=dtype)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        cold_ms, cold_has_nan = _time_forward(stack, s, z, single_mask, pair_mask)
        hot_times = []
        hot_has_nan = False
        for _ in range(args.iters):
            hot_ms, hot_nan = _time_forward(stack, s, z, single_mask, pair_mask)
            hot_times.append(hot_ms)
            hot_has_nan = hot_has_nan or hot_nan

    peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    hot_ms = sum(hot_times) / max(len(hot_times), 1)
    amortized_ms = (cold_ms + hot_ms * max(args.amortize_over - 1, 0)) / max(args.amortize_over, 1)
    # graph is active if: requested AND (superblock mode OR N in per-block range)
    graph_expected_active = bool(
        variant["use_graph"]
        and (
            graph_mode_actual == "superblock"
            or (graph_min <= args.seq_len <= graph_max)
        )
    )

    result = {
        "variant": args.variant,
        "label": variant["label"],
        "seq_len": args.seq_len,
        "cold_ms": cold_ms,
        "hot_ms": hot_ms,
        "amortized_ms": amortized_ms,
        "peak_memory_mb": peak_memory_mb,
        "graph_requested": bool(variant["use_graph"]),
        "graph_expected_active": graph_expected_active,
        "graph_mode": graph_mode_actual,
        "graph_min_tokens": graph_min,
        "graph_max_tokens": graph_max,
        "has_nan": bool(cold_has_nan or hot_has_nan),
    }
    print(f"RESULT_JSON:{json.dumps(result)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="48-layer PairFormer stack benchmark")
    parser.add_argument("--seq-lengths", type=str, default="128,256,384",
                        help="Comma-separated sequence lengths to benchmark")
    parser.add_argument("--variants", type=str,
                        default="baseline,fa4,fa4_cueq,fa4_cueq_graph",
                        help="Comma-separated variants to benchmark")
    parser.add_argument("--batch", type=int, default=1, help="Batch size")
    parser.add_argument("--iters", type=int, default=5,
                        help="Number of hot iterations after the cold pass")
    parser.add_argument("--amortize-over", type=int, default=5,
                        help="Report an amortized time over this many total uses")
    parser.add_argument("--graph-min-tokens", type=int, default=128,
                        help="Min tokens for CUDA Graph capture (default: 128)")
    parser.add_argument("--graph-max-tokens", type=int, default=384,
                        help="Max tokens for CUDA Graph capture (default: 384)")
    parser.add_argument("--graph-mode", type=str, default="per-block",
                        choices=["none", "per-block", "superblock"],
                        help="Graph capture mode (default: per-block)")
    parser.add_argument("--superblock-size", type=int, default=4,
                        help="Number of blocks per superblock graph (default: 4)")
    parser.add_argument("--c-s", type=int, default=384,
                        help="Single channel dimension (AF3 default: 384)")
    parser.add_argument("--c-z", type=int, default=128,
                        help="Pair channel dimension (AF3 default: 128)")
    parser.add_argument("--c-hidden-pair-bias", type=int, default=24)
    parser.add_argument("--no-heads-pair-bias", type=int, default=16)
    parser.add_argument("--c-hidden-mul", type=int, default=128)
    parser.add_argument("--c-hidden-pair-att", type=int, default=32)
    parser.add_argument("--no-heads-pair", type=int, default=4)
    parser.add_argument("--no-blocks", type=int, default=48)
    parser.add_argument("--transition-type", type=str, default="swiglu",
                        choices=["relu", "swiglu"])
    parser.add_argument("--transition-n", type=int, default=4)
    parser.add_argument("--pair-dropout", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--show-worker-logs", action="store_true",
                        help="Retain worker stdout/stderr in the parent process")
    parser.add_argument("--fail-fast", action="store_true",
                        help="Abort the benchmark on the first worker failure")

    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--variant", type=str, default="baseline", help=argparse.SUPPRESS)
    parser.add_argument("--seq-len", type=int, default=128, help=argparse.SUPPRESS)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.worker:
        main_worker(args)
    else:
        main_driver(args)


if __name__ == "__main__":
    main()