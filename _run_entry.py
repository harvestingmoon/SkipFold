"""Entry point called by run_openfold_kernels.sh.

Applies kernel patches then runs openfold3 predict. Executed as a file
(not a heredoc) so multiprocessing forkserver can re-import it cleanly.

The top-level code is guarded by `if __name__ == "__main__":` so that
DataLoader worker processes that re-import this module do not re-run
inference.

Args (positional via sys.argv):
    1  query_json
    2  ckpt_path
    3  output_dir
    4  use_fa4       ("true"/"false")
    5  use_hodlr     ("true"/"false")
    6  msa_server    ("true"/"false")
    18 graph_min_tokens
    19 graph_max_tokens
    20 graph_bucket_sizes
    21 graph_mode
    22 superblock_size
    23 precision
    24 chunk_size
    25 per_sample_token_cutoff
    26 use_cutedsl_transition
    27 use_deepfusion_transition
    28 use_fused_qkv_triangle_attention
    29 use_parallel_tmu
    30 use_torch_compile
    31 use_persistent_buffer
    32 use_warmstart_recycle
    33+ optional --runner-yaml <path>
"""

if __name__ == "__main__":
    import os
    import sys
    from pathlib import Path

    import yaml

    query_json   = sys.argv[1]
    ckpt_path    = sys.argv[2]
    output_dir   = sys.argv[3]
    use_fa4      = sys.argv[4].lower() == "true"
    use_hodlr    = sys.argv[5].lower() == "true"
    msa_server   = sys.argv[6].lower() == "true"
    sketch_rank  = int(sys.argv[7]) if len(sys.argv) > 7 and sys.argv[7].isdigit() else 64
    hodlr_block  = int(sys.argv[8]) if len(sys.argv) > 8 and sys.argv[8].isdigit() else 128
    hodlr_min_nt = int(sys.argv[9]) if len(sys.argv) > 9 and sys.argv[9].isdigit() else 512
    use_nystrom  = sys.argv[10].lower() == "true" if len(sys.argv) > 10 else False
    sampling_div = int(sys.argv[11]) if len(sys.argv) > 11 and sys.argv[11].isdigit() else 3
    use_sad      = sys.argv[12].lower() == "true" if len(sys.argv) > 12 else False
    sad_dilation = int(sys.argv[13]) if len(sys.argv) > 13 and sys.argv[13].isdigit() else 4
    sad_anchor_w = int(sys.argv[14]) if len(sys.argv) > 14 and sys.argv[14].isdigit() else 16
    use_fp8      = sys.argv[15].lower() == "true" if len(sys.argv) > 15 else False
    use_gbuckets = sys.argv[16].lower() == "true" if len(sys.argv) > 16 else False
    use_cueq     = sys.argv[17].lower() == "true" if len(sys.argv) > 17 else False
    graph_min_nt = int(sys.argv[18]) if len(sys.argv) > 18 and sys.argv[18].isdigit() else 128
    graph_max_nt = int(sys.argv[19]) if len(sys.argv) > 19 and sys.argv[19].isdigit() else 384
    graph_bucket_sizes = tuple(
        int(tok) for tok in sys.argv[20].split(",") if tok.strip()
    ) if len(sys.argv) > 20 and sys.argv[20].strip() else (128, 256, 384, 512, 768, 1024, 1536, 2048, 4096)
    graph_mode   = sys.argv[21] if len(sys.argv) > 21 else "per-block"
    superblock_size = int(sys.argv[22]) if len(sys.argv) > 22 and sys.argv[22].isdigit() else 4
    precision = sys.argv[23] if len(sys.argv) > 23 else "bf16-mixed"
    chunk_size_raw = sys.argv[24] if len(sys.argv) > 24 else "none"
    chunk_size = None if chunk_size_raw.lower() in ("none", "null", "") else int(chunk_size_raw)
    per_sample_token_cutoff_raw = sys.argv[25] if len(sys.argv) > 25 else ""
    per_sample_token_cutoff = (
        int(per_sample_token_cutoff_raw)
        if per_sample_token_cutoff_raw.strip() and per_sample_token_cutoff_raw.lstrip("-").isdigit()
        else None
    )
    use_cutedsl_transition = sys.argv[26].lower() == "true" if len(sys.argv) > 26 else False
    use_deepfusion_transition = sys.argv[27].lower() == "true" if len(sys.argv) > 27 else False
    use_fused_qkv_triangle_attention = sys.argv[28].lower() == "true" if len(sys.argv) > 28 else False
    use_parallel_tmu = sys.argv[29].lower() == "true" if len(sys.argv) > 29 else False
    use_torch_compile = sys.argv[30].lower() == "true" if len(sys.argv) > 30 else False
    use_persistent_buffer = sys.argv[31].lower() == "true" if len(sys.argv) > 31 else False
    use_warmstart_recycle = sys.argv[32].lower() == "true" if len(sys.argv) > 32 else False

    runner_yaml = None
    for i, arg in enumerate(sys.argv[33:], start=33):
        if arg == "--runner-yaml" and i + 1 < len(sys.argv):
            runner_yaml = sys.argv[i + 1]
            break

    # ── apply kernel patch BEFORE any openfold3 model code is imported ───────
    import patch_pairblock
    patch_pairblock.apply(
        use_fa4=use_fa4,
        use_count_hodlr=use_hodlr,
        sketch_rank=sketch_rank,
        hodlr_block=hodlr_block,
        hodlr_min_tokens=hodlr_min_nt,
        use_nystrom=use_nystrom,
        sampling_divisor=sampling_div,
        use_sad_hodlr=use_sad,
        sad_dilation=sad_dilation,
        sad_anchor_width=sad_anchor_w,
        use_fp8_transition=use_fp8,
        use_cutedsl_transition=use_cutedsl_transition,
        use_deepfusion_transition=use_deepfusion_transition,
        use_fused_qkv_triangle_attention=use_fused_qkv_triangle_attention,
        use_parallel_tmu=use_parallel_tmu,
        use_torch_compile=use_torch_compile,
        use_persistent_buffer=use_persistent_buffer,
        use_warmstart_recycle=use_warmstart_recycle,
        use_graph_buckets=use_gbuckets,
        graph_bucket_sizes=graph_bucket_sizes,
        graph_min_tokens=graph_min_nt,
        graph_max_tokens=graph_max_nt,
        graph_mode=graph_mode,
        superblock_size=superblock_size,
        use_cueq=use_cueq,
    )

    # ── now it is safe to import openfold3 ───────────────────────────────────
    from openfold3.run_openfold import predict

    os.makedirs(output_dir, exist_ok=True)
    # ── optional num_recycles override (for Pareto baseline) ─────────────
    num_recycles_override = os.environ.get("OF3_NUM_RECYCLES", "")
    if num_recycles_override.strip():
        num_recycles_override = int(num_recycles_override)
    else:
        num_recycles_override = None
    effective_runner_yaml = None
    if runner_yaml is not None:
        with open(runner_yaml) as f:
            runner_cfg = yaml.safe_load(f) or {}
    else:
        runner_cfg = {}
    runner_cfg.setdefault("pl_trainer_args", {})["precision"] = precision
    runner_cfg.setdefault("model_update", {}).setdefault("custom", {}).setdefault(
        "settings", {}
    ).setdefault("memory", {}).setdefault("eval", {})["chunk_size"] = chunk_size
    if per_sample_token_cutoff is not None:
        runner_cfg.setdefault("model_update", {}).setdefault("custom", {}).setdefault(
            "architecture", {}
        ).setdefault("heads", {})["per_sample_token_cutoff"] = per_sample_token_cutoff
    if num_recycles_override is not None:
        runner_cfg.setdefault("model_update", {}).setdefault("custom", {}).setdefault(
            "architecture", {}
        ).setdefault("shared", {})["num_recycles"] = num_recycles_override
    effective_runner_yaml = Path(output_dir) / "_openfoldkernels_runner.yaml"
    with open(effective_runner_yaml, "w") as f:
        yaml.safe_dump(runner_cfg, f, sort_keys=False)

    args = [
        "--query-json",            query_json,
        "--inference-ckpt-path",   ckpt_path,
        "--output-dir",            output_dir,
        "--use-msa-server",        str(msa_server).lower(),
    ]
    args += ["--runner-yaml", str(effective_runner_yaml)]

    # ── optional torch profiler (OF3_PROFILE=true) ───────────────────────────
    if os.environ.get("OF3_PROFILE", "false").lower() == "true":
        import torch
        from torch.profiler import profile, ProfilerActivity

        profile_dir = os.path.join(output_dir, "profiler_trace")
        os.makedirs(profile_dir, exist_ok=True)

        print(f"[profiler] torch profiler active → trace: {profile_dir}")
        with profile(
            activities=[ProfilerActivity.CUDA],
            record_shapes=False,
            with_stack=False,
        ) as prof:
            predict.main(args, standalone_mode=False)

        # Print top-30 ops by CUDA time
        print("\n" + "="*70)
        print("  TORCH PROFILER — Top 30 ops by CUDA time")
        print("="*70)
        print(prof.key_averages().table(
            sort_by="cuda_time_total",
            row_limit=30,
        ))
        summary_path = os.path.join(profile_dir, "profile_summary.txt")
        with open(summary_path, "w") as f:
            f.write(prof.key_averages().table(sort_by="cuda_time_total", row_limit=50))
        print(f"\n[profiler] Summary saved to {summary_path}")

        # Also export chrome trace for visualization
        trace_path = os.path.join(profile_dir, "trace.json")
        prof.export_chrome_trace(trace_path)
        print(f"[profiler] Chrome trace: {trace_path}  (open in chrome://tracing)")
    else:
        patch_pairblock.reset_pairformer_time()
        predict.main(args, standalone_mode=False)

    # ── report PairFormer GPU time ───────────────────────────────────────
    import json as _json
    pf_summary = patch_pairblock.get_pairformer_timing_summary()
    pf_summary.setdefault("pairformer_config", {})["runner_precision"] = precision
    pf_summary.setdefault("pairformer_config", {})["runner_chunk_size"] = chunk_size
    pf_summary.setdefault("pairformer_config", {})["runner_per_sample_token_cutoff"] = per_sample_token_cutoff
    timing_dir = output_dir  # base output dir
    os.makedirs(timing_dir, exist_ok=True)
    timing_json = os.path.join(timing_dir, "pairformer_timing.json")
    with open(timing_json, "w") as f:
        _json.dump(pf_summary, f, indent=2)

    # ── dump convergence norms ──────────────────────────────────────────
    conv_norms = patch_pairblock.get_convergence_norms()
    if conv_norms:
        conv_json = os.path.join(timing_dir, "convergence_norms.json")
        with open(conv_json, "w") as f:
            _json.dump(conv_norms, f)
        print(f"[timer] Recorded {len(conv_norms)} block-level update norms → {conv_json}")

    trunk = pf_summary["pairformer_scopes"].get("trunk", {})
    head = pf_summary["pairformer_scopes"].get("head", {})
    print(
        "[timer] PairFormer GPU time: "
        f"total={pf_summary['pairformer_cuda_time_ms']:.1f} ms  "
        f"trunk={trunk.get('total_ms', 0.0):.1f} ms "
        f"(calls={trunk.get('call_count', 0)}, first={trunk.get('first_call_ms')})  "
        f"head={head.get('total_ms', 0.0):.1f} ms "
        f"(calls={head.get('call_count', 0)}, first={head.get('first_call_ms')})"
    )