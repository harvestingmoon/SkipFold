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
    7+ optional --runner-yaml <path>
"""

if __name__ == "__main__":
    import sys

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

    runner_yaml = None
    for i, arg in enumerate(sys.argv[18:], start=18):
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
        use_graph_buckets=use_gbuckets,
        use_cueq=use_cueq,
    )

    # ── now it is safe to import openfold3 ───────────────────────────────────
    from openfold3.run_openfold import predict
    import os

    args = [
        "--query-json",            query_json,
        "--inference-ckpt-path",   ckpt_path,
        "--output-dir",            output_dir,
        "--use-msa-server",        str(msa_server).lower(),
    ]
    if runner_yaml:
        args += ["--runner-yaml", runner_yaml]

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
        predict.main(args, standalone_mode=False)

    # ── report PairFormer GPU time ───────────────────────────────────────
    import json as _json
    pf_ms = patch_pairblock.get_pairformer_time_ms()
    timing_dir = output_dir  # base output dir
    os.makedirs(timing_dir, exist_ok=True)
    timing_json = os.path.join(timing_dir, "pairformer_timing.json")
    with open(timing_json, "w") as f:
        _json.dump({"pairformer_cuda_time_ms": pf_ms, "pairformer_cuda_time_s": pf_ms / 1000.0}, f, indent=2)
    print(f"[timer] PairFormer stack GPU time: {pf_ms:.1f} ms")