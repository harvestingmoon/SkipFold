"""Quick test: does PairFormer block update magnitude follow power-law decay?

Patches PairformerBlockCute.forward to record ||Z_out - Z_in||_F after each block.
Runs one inference pass and fits a power law to the first K blocks.
"""
import json
import os
import sys
import math
import numpy as np

# Ensure kernels can be imported
_KERNEL_DIR = os.path.dirname(os.path.abspath(__file__)) + "/main_kernels"
_OF3_DIR = os.path.dirname(os.path.abspath(__file__)) + "/.."
for p in (_KERNEL_DIR, _OF3_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from pairformer_cute import PairformerBlockCute

# ── Record per-block update norms ─────────────────────────────────────────
_UPDATE_NORMS = []  # list of floats: ||Z_out - Z_in||_F for each block call

_orig_forward = PairformerBlockCute.forward

def _instrumented_forward(self, z, pair_mask, **kwargs):
    z_in = z.clone().detach()
    z_out = _orig_forward(self, z, pair_mask, **kwargs)
    update_norm = torch.norm(z_out - z_in, p='fro').item()
    _UPDATE_NORMS.append(update_norm)
    return z_out

PairformerBlockCute.forward = _instrumented_forward

# ── Patch PairBlock → PairformerBlockCute ─────────────────────────────────
import patch_pairblock

patch_pairblock.apply(
    use_fa4=True,
    use_cueq=True,
    use_graph_buckets=False,
    use_parallel_tmu=False,
)

# Write a minimal runner config
import yaml
from pathlib import Path

query_json = sys.argv[1] if len(sys.argv) > 1 else "casp16_ablation/queries/T0271s6.json"
output_dir = "/tmp/convergence_test"
os.makedirs(output_dir, exist_ok=True)

runner_cfg = {
    "pl_trainer_args": {"precision": "bf16-mixed"},
    "model_update": {
        "custom": {
            "settings": {"memory": {"eval": {"chunk_size": None}}}
        }
    }
}
runner_yaml = os.path.join(output_dir, "_runner.yaml")
with open(runner_yaml, "w") as f:
    yaml.safe_dump(runner_cfg, f)

ckpt_path = os.path.expanduser("~/.openfold3/of3-p2-155k.pt")

print(f"[test_convergence] Running inference on {query_json}...")
print(f"[test_convergence] Blocks instrumented: recording ||Z_out - Z_in||_F")

_UPDATE_NORMS.clear()

from openfold3.run_openfold import predict

args = [
    "--query-json", query_json,
    "--inference-ckpt-path", ckpt_path,
    "--output-dir", output_dir,
    "--use-msa-server", "false",
    "--runner-yaml", runner_yaml,
]

patch_pairblock.reset_pairformer_time()
predict.main(args, standalone_mode=False)

# ── Analysis ──────────────────────────────────────────────────────────────
norms = np.array(_UPDATE_NORMS)
print(f"\n[test_convergence] Recorded {len(norms)} block updates")
print(f"[test_convergence] Update norms per block:")
for i, n in enumerate(norms):
    print(f"  block {i:3d}: ||dZ|| = {n:.6f}")

# Number of blocks per recycling iteration
# PairFormer trunk: 48 blocks x 4 recycling iterations = 192 block calls
print(f"\n[test_convergence] Assuming 48 blocks per trunk call, 4 recycling iterations:")
if len(norms) >= 48:
    for cycle in range(min(4, len(norms)//48)):
        start = cycle * 48
        end = start + 48
        cycle_norms = norms[start:end]
        print(f"\n  Recycling cycle {cycle+1} (blocks {start}-{end-1}):")
        for i, n in enumerate(cycle_norms):
            print(f"    block {i:3d}: ||dZ|| = {n:.6f}")

        # Fit power law to this cycle
        if len(cycle_norms) > 5:
            K = 10
            x = np.arange(1, K+1, dtype=np.float64)
            y = cycle_norms[:K]
            log_x = np.log(x)
            log_y = np.log(y + 1e-10)
            coeffs = np.polyfit(log_x, log_y, 1)
            alpha = -coeffs[0]
            log_C = coeffs[1]
            C = np.exp(log_C)
            print(f"\n    Power-law fit from first {K} blocks: ||dZ_i|| ~ {C:.4f} * i^{-alpha:.4f}")
            print(f"    Decay exponent alpha = {alpha:.4f}")

            if len(cycle_norms) >= 48:
                pred_48 = C * (48 ** (-alpha))
                actual_48 = cycle_norms[47]
                print(f"    Predicted ||dZ_48|| = {pred_48:.6f}")
                print(f"    Actual    ||dZ_48|| = {actual_48:.6f}")
                print(f"    Prediction error = {abs(pred_48 - actual_48) / (actual_48 + 1e-10) * 100:.1f}%")

                pred_remaining = sum(C * (i ** (-alpha)) for i in range(K+1, 49))
                actual_remaining = sum(cycle_norms[K:48])
                total_update = sum(cycle_norms[:48])
                print(f"    Predicted remaining ||dZ|| (blocks {K+1}-48) = {pred_remaining:.4f}")
                print(f"    Actual    remaining ||dZ||               = {actual_remaining:.4f}")
                print(f"    Remaining fraction of total = {actual_remaining / (total_update + 1e-10) * 100:.1f}%")

print("\n[test_convergence] Done.")
