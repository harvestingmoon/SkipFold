"""
CASP16 Ablation Study — Accuracy Test
======================================
Filters CASP16 regular-category proteins with sequence length > 512,
then runs OpenFold3 inference under four configurations:

  1. Baseline  : exact TMU, no FA4
  2. HODLR-only: Count-HODLR r=32, no FA4
  3. FA4-only  : FA4 triangle attention, exact TMU
  4. HODLR+FA4 : Count-HODLR r=32 + FA4

Metrics collected per target × config:
  - mean pLDDT (from confidences JSON, sample 1)
  - Cα RMSD vs Baseline (using gemmi)

Usage:
  cd /home/ubuntu/openfold-3/openfoldkernels
  python3 tests/accuracy_test.py [--max-targets N] [--out-dir DIR]
  python3 tests/accuracy_test.py --diverse 3                         # 3 diverse targets
  python3 tests/accuracy_test.py --targets T0271s6,T0240,T0218        # specific targets

cd /home/ubuntu/openfold-3/openfoldkernels
source ~/miniconda3/bin/activate kernel

# All 39 targets >= 512 residues — takes ~hours
python3 tests/accuracy_test.py --min-len 513 --max-targets 39 --out-dir ./casp16_nystrom_ablation

# Top 3 shortest (fastest test): T1228v1 (545), T0271s6 (587), T1239v1 (620)
python3 tests/accuracy_test.py --min-len 513 --max-targets 3 --out-dir ./casp16_nystrom_ablation

# Specific targets you know work:
python3 tests/accuracy_test.py --targets T0271s6,T0272s6,T0240 --out-dir ./casp16_nystrom_ablation


"""

import argparse
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import gemmi
import numpy as np

# ─── paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).resolve().parent.parent        # openfoldkernels/
RUNNER_SH    = SCRIPT_DIR / "run_openfold_kernels.sh"
CASP16_DIR   = Path(
    "~/.cache/huggingface/hub/datasets--center4casp--CASP16/"
    "snapshots/303799ec56d4830381c0527792e49ba4d105995a"
).expanduser()
PRED_REGULAR = CASP16_DIR / "predictions" / "regular"

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

CONFIGS = [
    {
        "name": "baseline",
        "label": "Baseline (exact TMU, no FA4)",
        "env": {"OF3_USE_FA4": "false", "OF3_USE_HODLR": "false"},
    },
    {
        "name": "hodlr_only",
        "label": "Nyström div=4 (no FA4)",
        "env": {"OF3_USE_FA4": "false", "OF3_USE_HODLR": "true",
                "OF3_SKETCH_RANK": "128",
                "OF3_USE_NYSTROM": "true",
                "OF3_SAMPLING_DIVISOR": "4"},
    },
    {
        "name": "fa4_only",
        "label": "FA4-only (no HODLR)",
        "env": {"OF3_USE_FA4": "true", "OF3_USE_HODLR": "false"},
    },
    {
        "name": "hodlr_fa4",
        "label": "Nyström div=4 + FA4",
        "env": {"OF3_USE_FA4": "true", "OF3_USE_HODLR": "true",
                "OF3_SKETCH_RANK": "128",
                "OF3_USE_NYSTROM": "true",
                "OF3_SAMPLING_DIVISOR": "4"},
    },
]



def extract_sequence_from_archive(tar_path: Path) -> tuple[str, str]:
    """Return (sequence, first_member_name) from a CASP prediction archive."""
    with tarfile.open(tar_path, "r:gz") as tf:
        members = [m for m in tf.getmembers() if not m.isdir()]
        if not members:
            return "", ""
        m = members[0]
        f = tf.extractfile(m)
        if f is None:
            return "", ""
        content = f.read().decode("latin-1")
        residues: dict[int, str] = {}
        for line in content.splitlines():
            if line.startswith("ATOM") and " CA " in line:
                try:
                    resnum = int(line[22:26])
                    resname = line[17:20].strip()
                    residues[resnum] = AA3TO1.get(resname, "X")
                except (ValueError, IndexError):
                    pass
        seq = "".join(residues[k] for k in sorted(residues))
        return seq, m.name


def get_casp16_targets(min_len: int = 513) -> list[dict]:
    """Scan CASP16 regular targets and return those with len >= min_len."""
    targets = []
    for fname in sorted(PRED_REGULAR.iterdir()):
        if not fname.name.endswith(".tar.gz"):
            continue
        target_id = fname.name.replace(".tar.gz", "")
        try:
            seq, _ = extract_sequence_from_archive(fname)
            if len(seq) >= min_len:
                targets.append({"id": target_id, "seq": seq, "length": len(seq)})
        except Exception as e:
            print(f"  [warn] {target_id}: {e}")
    return sorted(targets, key=lambda t: t["length"])


def make_query_json(target_id: str, sequence: str, out_path: Path) -> None:
    """Write a minimal OF3 query JSON for a single-chain protein."""
    query = {
        "queries": {
            target_id: {
                "chains": [
                    {
                        "molecule_type": "protein",
                        "chain_ids": ["A"],
                        "sequence": sequence,
                    }
                ]
            }
        }
    }
    out_path.write_text(json.dumps(query, indent=2))


def run_config(
    query_json: Path,
    config: dict,
    out_dir: Path,
    msa_server: bool = True,
) -> bool:
    """Run one inference config. Returns True on success."""
    env = os.environ.copy()
    env.update(config["env"])
    env["OF3_MSA_SERVER"] = "true" if msa_server else "false"
    env["OF3_OUTPUT"] = str(out_dir)

    cmd = ["bash", str(RUNNER_SH), str(query_json)]
    print(f"    → {config['label']}")
    print(f"      FA4={config['env'].get('OF3_USE_FA4','?')}  "
          f"HODLR={config['env'].get('OF3_USE_HODLR','?')}  "
          f"Nyström={config['env'].get('OF3_USE_NYSTROM','?')}  "
          f"Div={config['env'].get('OF3_SAMPLING_DIVISOR','N/A')}")
    print(f"      output: {out_dir}")
    sys.stdout.flush()

    result = subprocess.run(
        cmd,
        env=env,
        cwd=str(SCRIPT_DIR),
    )
    if result.returncode != 0:
        print(f"    [ERROR] Config '{config['name']}' failed (exit {result.returncode})")
        return False
    return True


def find_sample1_cif(results_dir: Path, target_id: str) -> Path | None:
    """Find the sample_1 CIF file under results_dir/target_id/seed_*/.
    Verifies the target_id appears in the filename to avoid cross-target matches."""
    for pattern in [
        f"{target_id}/seed_*/*_sample_1_model.cif",
        f"{target_id}/seed_*/*_sample_*_model.cif",
        "*/seed_*/*_sample_1_model.cif",
        "*/seed_*/*_sample_*_model.cif",
    ]:
        for cif in sorted(results_dir.glob(pattern)):
            if target_id in cif.stem:
                return cif
    return None


def find_confidences_json(results_dir: Path, target_id: str) -> Path | None:
    """Find sample_1 confidences JSON under results_dir/target_id/seed_*/.
    Verifies the target_id appears in the filename."""
    for pattern in [
        f"{target_id}/seed_*/*_sample_1_confidences.json",
        f"{target_id}/seed_*/*_sample_*_confidences.json",
        "*/seed_*/*_sample_1_confidences.json",
        "*/seed_*/*_sample_*_confidences.json",
    ]:
        for jf in sorted(results_dir.glob(pattern)):
            if target_id in jf.stem:
                return jf
    return None


def mean_plddt(conf_json: Path) -> float | None:
    """Return mean pLDDT from a confidences JSON file."""
    try:
        with open(conf_json) as f:
            data = json.load(f)
        scores = data.get("plddt", [])
        return float(np.mean(scores)) if scores else None
    except Exception:
        return None


def ca_rmsd(cif_a: Path, cif_b: Path) -> float | None:
    """Compute Cα RMSD between two CIF structures (aligned by residue index)."""
    def get_ca(path: Path) -> dict[tuple, np.ndarray]:
        st = gemmi.read_structure(str(path))
        coords: dict[tuple, np.ndarray] = {}
        for model in st:
            for chain in model:
                for res in chain:
                    for atom in res:
                        if atom.name == "CA":
                            key = (chain.name, res.seqid.num)
                            coords[key] = np.array(atom.pos.tolist())
            break  # first model only
        return coords

    try:
        ca_a = get_ca(cif_a)
        ca_b = get_ca(cif_b)
        common = sorted(set(ca_a.keys()) & set(ca_b.keys()))
        if not common:
            return None
        pts_a = np.stack([ca_a[k] for k in common])
        pts_b = np.stack([ca_b[k] for k in common])
        diff = pts_a - pts_b
        return float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))
    except Exception as e:
        print(f"      [warn] RMSD error: {e}")
        return None


# ─── main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="CASP16 ablation study")
    parser.add_argument(
        "--max-targets", type=int, default=5,
        help="Max number of CASP16 targets to include (shortest first). Default=5",
    )
    parser.add_argument(
        "--out-dir", type=str,
        default=str(SCRIPT_DIR / "casp16_ablation"),
        help="Root output directory",
    )
    parser.add_argument(
        "--min-len", type=int, default=513,
        help="Minimum sequence length for target selection (default=513)",
    )
    parser.add_argument(
        "--target", type=str, default=None,
        help="Run only a specific target ID (skip auto-selection)",
    )
    parser.add_argument(
        "--targets", type=str, default=None,
        help="Comma-separated list of specific target IDs to run (e.g. T0271s6,T0272s6,T0240)",
    )
    parser.add_argument(
        "--diverse", type=int, default=0,
        help="Select N targets from diverse length buckets. N=3 picks one each from [500-800), [800-1200), [1200-1800). Uses fixed random seed per bucket.",
    )
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    query_dir = out_root / "queries"
    query_dir.mkdir(exist_ok=True)

    # ── 1. Select targets ────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  CASP16 Ablation Study")
    print("=" * 70)
    print(f"\n[1/4] Scanning CASP16 regular targets (len >= {args.min_len})...")

    all_targets = get_casp16_targets(min_len=args.min_len)
    print(f"  Found {len(all_targets)} targets with length >= {args.min_len}")

    if args.diverse > 0:
        # Bucket targets by length for diverse sampling
        buckets = [
            ("500-800",    500,  800),
            ("800-1200",    800, 1200),
            ("1200-1800",  1200, 1800),
        ]
        selected = []
        for i in range(min(args.diverse, len(buckets))):
            label, lo, hi = buckets[i]
            pool = [t for t in all_targets if lo <= t["length"] < hi]
            if not pool:
                print(f"  [warn] No targets in bucket {label}")
                continue
            rng = np.random.RandomState(42 + i)
            pick = pool[rng.randint(0, len(pool))]
            pick["bucket"] = label
            selected.append(pick)
            print(f"  Bucket {label}: {len(pool)} candidates → picked {pick['id']} ({pick['length']} res)")
    elif args.targets:
        ids = [x.strip() for x in args.targets.split(",") if x.strip()]
        selected = [t for t in all_targets if t["id"] in ids]
        # Maintain the order specified by --targets
        order = {tid: i for i, tid in enumerate(ids)}
        selected = sorted(selected, key=lambda t: order.get(t["id"], 999))
        missing = set(ids) - {t["id"] for t in selected}
        if missing:
            print(f"  [warn] Targets not found or too short: {missing}")
    elif args.target:
        selected = [t for t in all_targets if t["id"] == args.target]
        if not selected:
            print(f"  [ERROR] Target '{args.target}' not found or len < {args.min_len}")
            sys.exit(1)
    else:
        selected = all_targets[: args.max_targets]

    print(f"  Selected {len(selected)} targets:")
    for t in selected:
        print(f"    {t['id']:20s}  {t['length']:5d} residues")

    # ── 2. Build query JSONs ─────────────────────────────────────────────────
    print("\n[2/4] Creating query JSON files...")
    for t in selected:
        qpath = query_dir / f"{t['id']}.json"
        make_query_json(t["id"], t["seq"], qpath)
        t["query_json"] = qpath
        print(f"  {t['id']:20s} → {qpath}")

    # ── 3. Run inference ─────────────────────────────────────────────────────
    print(f"\n[3/4] Running inference (4 configs × {len(selected)} targets)...")
    print("  MSA is fetched fresh per target, then reused across the 4 configs.\n")

    results: dict[str, dict] = {}   # target_id → {config_name → {plddt, cif_path}}

    for t in selected:
        tid = t["id"]
        results[tid] = {}
        print(f"\n  ── Target: {tid} ({t['length']} residues) ──")

        # Clear MSA cache before the FIRST config only (reused for configs 2-4)
        subprocess.run(["rm", "-rf", "/tmp/of3-of-ubuntu/"], check=False)

        first_config = True
        for cfg in CONFIGS:
            cfg_name = cfg["name"]
            results_dir = out_root / f"results_{cfg_name}"
            results_dir.mkdir(parents=True, exist_ok=True)

            # Skip if already done (CIF exists from a previous run)
            existing_cif = find_sample1_cif(results_dir, tid)
            if existing_cif and existing_cif.exists():
                print(f"    ✓ {cfg['label']} — already done, skipping")
                conf_json = find_confidences_json(results_dir, tid)
                results[tid][cfg_name] = {
                    "cif": existing_cif,
                    "plddt": mean_plddt(conf_json) if conf_json else None,
                    "done": True,
                }
                first_config = False
                continue

            success = run_config(
                query_json=t["query_json"],
                config=cfg,
                out_dir=results_dir,
                msa_server=True,
            )

            cif_path  = find_sample1_cif(results_dir, tid)
            conf_json = find_confidences_json(results_dir, tid)
            plddt     = mean_plddt(conf_json) if conf_json else None

            results[tid][cfg_name] = {
                "cif": cif_path,
                "plddt": plddt,
                "done": success,
            }

            pstr = f"pLDDT={plddt:.2f}" if plddt is not None else "pLDDT=N/A"
            print(f"    {'✓' if success else '✗'} {cfg['label']} — {pstr}")
            first_config = False

    # ── 4. Compute RMSD vs baseline ──────────────────────────────────────────
    print("\n[4/4] Computing Cα RMSD vs Baseline...")
    for t in selected:
        tid = t["id"]
        baseline_cif = results[tid].get("baseline", {}).get("cif")
        if not baseline_cif or not Path(str(baseline_cif)).exists():
            print(f"  {tid}: No baseline CIF — skipping RMSD")
            continue
        for cfg in CONFIGS[1:]:
            cfg_name = cfg["name"]
            cfg_cif = results[tid].get(cfg_name, {}).get("cif")
            if cfg_cif and Path(str(cfg_cif)).exists():
                rmsd = ca_rmsd(Path(str(baseline_cif)), Path(str(cfg_cif)))
                results[tid][cfg_name]["rmsd_vs_baseline"] = rmsd
            else:
                results[tid][cfg_name]["rmsd_vs_baseline"] = None

    # ── 5. Print & save summary ──────────────────────────────────────────────
    print("\n" + "=" * 100)
    print("  CASP16 ABLATION RESULTS")
    print("=" * 100)
    print("\n  Configurations:")
    for i, cfg in enumerate(CONFIGS, 1):
        print(f"    [{i}] {cfg['label']}")

    # Header
    print(f"\n  {'Target':<18} {'Len':>5}", end="")
    for cfg in CONFIGS:
        print(f"  {'pLDDT':>8}  {'RMSD':>8}", end="")
    print()
    print("  " + "-" * 18 + "-" * 6 + ("  " + "-" * 8 + "  " + "-" * 8) * len(CONFIGS))

    summary_rows = []
    for t in selected:
        tid = t["id"]
        row_data = {"target": tid, "length": t["length"]}
        print(f"  {tid:<18} {t['length']:>5}", end="")
        for cfg in CONFIGS:
            cfg_name = cfg["name"]
            r = results[tid].get(cfg_name, {})
            plddt = r.get("plddt")
            rmsd  = r.get("rmsd_vs_baseline")
            pstr  = f"{plddt:>8.2f}" if plddt is not None else "     N/A"
            if cfg_name == "baseline":
                rstr = "     ref"
            else:
                rstr = f"{rmsd:>8.3f}" if rmsd is not None else "     N/A"
            print(f"  {pstr}  {rstr}", end="")
            row_data[f"{cfg_name}_plddt"] = plddt
            row_data[f"{cfg_name}_rmsd"]  = rmsd
        print()
        summary_rows.append(row_data)

    # Averages
    print("  " + "-" * 18 + "-" * 6 + ("  " + "-" * 8 + "  " + "-" * 8) * len(CONFIGS))
    print(f"  {'AVERAGE':<18} {'':>5}", end="")
    for cfg in CONFIGS:
        plddts = [r[f"{cfg['name']}_plddt"] for r in summary_rows
                  if r.get(f"{cfg['name']}_plddt") is not None]
        rmsds  = [r[f"{cfg['name']}_rmsd"]  for r in summary_rows
                  if r.get(f"{cfg['name']}_rmsd")  is not None]
        pstr = f"{np.mean(plddts):>8.2f}" if plddts else "     N/A"
        rstr = f"{np.mean(rmsds):>8.3f}" if rmsds else "     N/A"
        if cfg["name"] == "baseline":
            rstr = "     ref"
        print(f"  {pstr}  {rstr}", end="")
    print()

    print("=" * 100)
    print("  RMSD = Cα RMSD (Å) vs Baseline (lower = closer to exact computation)")
    print("  pLDDT = mean per-residue pLDDT 0–100 (higher = more confident)")
    print("=" * 100)

    # Save results JSON
    results_file = out_root / "ablation_results.json"
    serializable = {}
    for tid, configs in results.items():
        serializable[tid] = {}
        for cname, d in configs.items():
            serializable[tid][cname] = {
                k: str(v) if isinstance(v, Path) else v
                for k, v in d.items()
            }
    with open(results_file, "w") as f:
        json.dump({"summary": summary_rows, "details": serializable}, f, indent=2)
    print(f"\n  Full results saved to: {results_file}")


if __name__ == "__main__":
    main()
