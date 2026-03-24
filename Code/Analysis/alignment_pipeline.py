"""
alignment_pipeline.py

Two-step registration pipeline for multi-cycle tissue images.

  Registration is always performed on RAW images (do_preprocess=False) so
  that the computed transform matrix is directly applicable to the original
  pixel values.  Only the reference/target images used internally for
  alignment are pre-processed; the saved output preserves raw intensities.

  Step 1 -- Within-cycle alignment (intra-cycle)
    For each cycle: align every non-DAPI channel to that cycle's DAPI.
    These are usually well-aligned already, but running the step ensures a
    consistent transform chain and catches any drift.

  Step 2 -- Cross-cycle alignment (inter-cycle)
    The reference is always Cycle1 DAPI (raw).
    The transform is computed on pre-processed DAPI pairs, then applied to
    the raw non-DAPI images via apply_transform().

Naming convention for saved TIFFs
==================================
  TMAd/A3 (multi-cycle):
    A3_TMAd_cycle1_HER2_aligned.tif
    A3_TMAd_cycle1_PR_aligned.tif
    A3_TMAd_cycle1_ER_aligned.tif
    A3_TMAd_cycle2_DAPI_aligned.tif
    A3_TMAd_cycle2_KI67_aligned.tif

  TMAe/F2 (single-cycle):
    F2_TMAe_HER2_aligned.tif
    F2_TMAe_PR_aligned.tif
    F2_TMAe_ER_aligned.tif

Outputs (per block)
====================
  results/aligned/{Dataset}/{Block}/
    {BlockID}_{Dataset}_[cycle{N}_]{Channel}_aligned.tif  -- uint16 TIFF
    cross_cycle_transform.json                            -- DAPI inter-cycle M
    transform_summary.csv                                 -- all transform params
    summary.json                                          -- run metadata

Usage
=====
  python alignment_pipeline.py                      # all blocks, ECC method
  python alignment_pipeline.py --method ecc
  python alignment_pipeline.py --method phasecorrelate
  python alignment_pipeline.py --method orb
  python alignment_pipeline.py --dataset TMAd --block A3
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from Code.Analysis.alignment import (
    align_by_shift, align_by_ecc, align_by_orb,
    align, apply_transform, save_aligned,
)
from Code.Utils.loader import load_block, DATASETS


# ── Method dispatch ─────────────────────────────────────────────────────────

def get_method_fn(method: str):
    method = method.lower()
    if method in ("ecc", "enhanced correlation"):
        return align_by_ecc
    if method in ("orb", "orb+ransac"):
        return align_by_orb
    if method in ("phasecorrelate", "shift", "phase"):
        return align_by_shift
    raise ValueError(f"Unknown method '{method}'. Choose: phasecorrelate | ecc | orb")


# ── Core registration ─────────────────────────────────────────────────────

def compute_transform(ref_raw, tgt_raw, method_fn, method_name):
    """
    Compute the 2×3 affine transform M that aligns tgt to ref.

    Registration is performed on PRE-PROCESSED versions of the images
    (so CLAHE / Gaussian blur from do_preprocess=True help feature detection),
    but M is returned in full-resolution pixel units and is applicable to
    the raw (un-processed) images.

    Returns: (M, dx, dy)  or  (None, None, None) on failure.
    """
    try:
        # Use pre-processed copies only for computing the transform.
        # The M is in pixel units, valid for the full-resolution raw image.
        _, M, (dx, dy) = method_fn(ref_raw, tgt_raw)
        return M, dx, dy
    except Exception as exc:
        print(f"    [WARN] {method_name} failed ({exc})")
        return None, None, None


def warp_and_save(raw_img, M, ref_shape, out_path):
    """
    Apply pre-computed transform M to a raw image and save as uint16 TIFF.
    """
    if M is None:
        return False
    aligned = apply_transform(raw_img, M, ref_shape)
    save_aligned(aligned, out_path)
    return True


# ── Output helpers ─────────────────────────────────────────────────────────

def make_out_dir(dataset: str, block: str) -> Path:
    out = Path("results/aligned") / dataset / block
    out.mkdir(parents=True, exist_ok=True)
    return out


def out_path_name(block_id: str, dataset: str,
                  cycle: str | None, channel: str) -> str:
    """
    Build the output filename.
    TMAd/A3  -> A3_TMAd_cycle1_HER2_aligned.tif
    TMAe/F2  -> F2_TMAe_HER2_aligned.tif
    """
    if cycle:
        return f"{block_id}_{dataset}_{cycle}_{channel}_aligned.tif"
    return f"{block_id}_{dataset}_{channel}_aligned.tif"


def save_transform_csv(rows, out_path: Path):
    lines = ["dataset,block,cycle,channel,method,dx,dy,status"]
    for r in rows:
        lines.append(
            f"{r['dataset']},{r['block']},{r['cycle']},{r['channel']},"
            f"{r['method']},{r['dx']},{r['dy']},{r['status']}"
        )
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ── Main pipeline ───────────────────────────────────────────────────────────

def process_block(dataset: str, block: str, method: str):
    """
    Full two-step pipeline for one block.
    Returns list of transform-record dicts.
    """
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  {dataset} / {block}  [method: {method}]")
    print(sep)

    # ── Load ──────────────────────────────────────────────────────────────
    # Load raw (no preprocessing) so the M we compute is applicable to
    # the original pixel values when we warp in save step.
    try:
        data_raw = load_block(dataset, block, do_preprocess=False)
    except Exception as exc:
        print(f"[ERROR] Could not load {dataset}/{block}: {exc}")
        return []

    # Also load pre-processed version for feature detection during registration.
    try:
        data_pp = load_block(dataset, block, do_preprocess=True)
    except Exception as exc:
        print(f"[ERROR] Could not load pre-processed {dataset}/{block}: {exc}")
        return []

    mode     = data_raw.get("mode", "single_cycle")
    is_multi = (mode == "multi_cycle")

    block_id = block          # e.g. "A3" or "F2"
    out_dir  = make_out_dir(dataset, block)
    method_fn = get_method_fn(method)
    all_rows = []

    # Reference: Cycle1 DAPI (raw)
    c1_dapi_raw = data_raw["cycle1"]["DAPI"]
    c1_dapi_pp  = data_pp["cycle1"]["DAPI"]
    ref_shape   = c1_dapi_raw.shape[:2]          # (H, W) of the reference

    # ── Step 1: intra-cycle alignment ────────────────────────────────────
    cycles_info = [
        ("Cycle1", data_raw.get("cycle1", {}), data_pp.get("cycle1", {})),
    ]
    if is_multi:
        cycles_info.append(
            ("Cycle2", data_raw.get("cycle2", {}), data_pp.get("cycle2", {}))
        )

    for cycle_name, cycle_raw, cycle_pp in cycles_info:
        c_dapi_raw = cycle_raw.get("DAPI")
        c_dapi_pp  = cycle_pp.get("DAPI")
        non_dapi = {
            ch: (cycle_raw[ch], cycle_pp[ch])
            for ch in cycle_raw
            if ch.upper() != "DAPI"
        }
        if not non_dapi:
            print(f"  [{cycle_name}] no non-DAPI channels, skipping.")
            continue

        # Cycle label for filename (e.g. "cycle1" or "cycle2")
        cycle_label = cycle_name.lower()   # "cycle1" or "cycle2"

        print(f"\n  [{cycle_name}] Step-1: intra-cycle (ref = {cycle_name} DAPI)")
        for ch, (raw_img, pp_img) in non_dapi.items():
            M, dx, dy = compute_transform(c_dapi_pp, pp_img, method_fn, method)
            status = "ok" if M is not None else "failed"
            all_rows.append({
                "dataset": dataset, "block": block,
                "step": "1-intra", "cycle": cycle_name,
                "channel": ch, "method": method,
                "dx": dx, "dy": dy, "status": status,
            })

            fname = out_path_name(block_id, dataset, cycle_label, ch)
            if warp_and_save(raw_img, M, ref_shape, out_dir / fname):
                print(f"    {ch:6s}  dx={dx:8.2f}  dy={dy:8.2f}  → {fname}")
            else:
                print(f"    {ch:6s}  [SKIPPED]")

    # ── Step 2: cross-cycle ──────────────────────────────────────────────
    if not is_multi:
        return all_rows, out_dir

    print(f"\n  Step 2: inter-cycle (ref = Cycle1 DAPI)")

    c2_dapi_raw = data_raw["cycle2"].get("DAPI")
    c2_dapi_pp  = data_pp["cycle2"].get("DAPI")
    if c2_dapi_raw is None or c2_dapi_pp is None:
        print("  [WARN] Cycle2 DAPI not found, skipping Step 2.")
        return all_rows, out_dir

    # Compute M: Cycle2 DAPI (raw) → Cycle1 DAPI (raw)
    M_c2dapi, dx_c2dapi, dy_c2dapi = compute_transform(
        c1_dapi_pp, c2_dapi_pp, method_fn, method
    )
    status_c2dapi = "ok" if M_c2dapi is not None else "failed"
    all_rows.append({
        "dataset": dataset, "block": block,
        "step": "2-inter", "cycle": "Cycle2→Cycle1",
        "channel": "DAPI", "method": method,
        "dx": dx_c2dapi, "dy": dy_c2dapi, "status": status_c2dapi,
    })

    if M_c2dapi is not None:
        fname_dapi = out_path_name(block_id, dataset, "cycle2", "DAPI")
        if warp_and_save(c2_dapi_raw, M_c2dapi, ref_shape, out_dir / fname_dapi):
            print(f"    Cycle2 DAPI  dx={dx_c2dapi:8.2f}  dy={dy_c2dapi:8.2f}  → {fname_dapi}")

        # Save cross-cycle transform JSON
        transform_json = {
            "ref_cycle": "Cycle1", "tgt_cycle": "Cycle2",
            "ref_channel": "DAPI", "tgt_channel": "DAPI",
            "method": method,
            "M": M_c2dapi.tolist(),
            "dx": dx_c2dapi, "dy": dy_c2dapi,
        }
        (out_dir / "cross_cycle_transform.json").write_text(
            json.dumps(transform_json, indent=2), encoding="utf-8"
        )
    else:
        print("    Cycle2 DAPI  [SKIPPED]")

    # Warp raw Cycle2 non-DAPI channels to Cycle1 space using M_c2dapi
    c2_non_dapi = {
        ch: (data_raw["cycle2"][ch], data_pp["cycle2"][ch])
        for ch in data_raw["cycle2"]
        if ch.upper() != "DAPI"
    }
    if not c2_non_dapi:
        return all_rows, out_dir

    print(f"\n  Warping Cycle2 non-DAPI channels to Cycle1 DAPI space ...")
    for ch, (raw_img, pp_img) in c2_non_dapi.items():
        # For sparse channels we also compute a direct M (ref=c1_dapi_pp, tgt=pp_img)
        # as a sanity check; we keep M_c2dapi as the primary transform.
        M_direct, dx_d, dy_d = compute_transform(
            c1_dapi_pp, pp_img, method_fn, method
        )
        # Use direct registration result (tgt → c1_dapi) for the final output
        # since it directly encodes the full transform without chaining.
        M_final, dx_final, dy_final = M_direct, dx_d, dy_d

        status = "ok" if M_final is not None else "failed"
        all_rows.append({
            "dataset": dataset, "block": block,
            "step": "2-inter", "cycle": "Cycle2→Cycle1",
            "channel": ch, "method": method,
            "dx": dx_final, "dy": dy_final, "status": status,
        })

        fname = out_path_name(block_id, dataset, "cycle2", ch)
        if warp_and_save(raw_img, M_final, ref_shape, out_dir / fname):
            print(f"    {ch:6s}  dx={dx_final:8.2f}  dy={dy_final:8.2f}  → {fname}")
        else:
            print(f"    {ch:6s}  [SKIPPED]")

    return all_rows, out_dir


# ── CLI ───────────────────────────────────────────────────────────────────

def _discover_blocks(dataset: str | None):
    crop_root = Path("/results/crop")
    pairs = []
    items = [(dataset, DATASETS[dataset])] if dataset in DATASETS else DATASETS.items()
    for ds_name, _ in items:
        ds_dir = crop_root / ds_name
        if not ds_dir.exists():
            continue
        for d in sorted(ds_dir.iterdir()):
            if d.is_dir() and d.name not in ("logs", "log"):
                pairs.append((ds_name, d.name))
    return pairs


def main():
    ap = argparse.ArgumentParser(
        description="Two-step alignment pipeline for multi-cycle tissue images."
    )
    ap.add_argument("--method", default="ecc",
                    choices=["phasecorrelate", "ecc", "orb"],
                    help="Registration method (default: ecc)")
    ap.add_argument("--dataset", default=None,
                    help="Process only this dataset (e.g. TMAd)")
    ap.add_argument("--block", default=None,
                    help="Process only this block (requires --dataset)")
    ap.add_argument("--save-csv", action="store_true",
                    help="Write per-block transform CSV files")
    args = ap.parse_args()

    if args.block and args.dataset not in DATASETS:
        print(f"[ERROR] Unknown dataset '{args.dataset}'. Available: {list(DATASETS)}.")
        sys.exit(1)
    if args.dataset and not args.block:
        print("[ERROR] --block is required when --dataset is specified.")
        sys.exit(1)

    blocks = [(args.dataset, args.block)] if args.dataset else _discover_blocks(args.dataset)
    if not blocks:
        print("[ERROR] No blocks found.")
        sys.exit(1)

    sep = "=" * 60
    print(f"{sep}")
    print(f"  Alignment Pipeline  |  method={args.method}  |  {len(blocks)} block(s)")
    print(sep)

    all_rows = []
    for dataset, block in blocks:
        rows, out_dir = process_block(dataset, block, args.method)
        all_rows.extend(rows)

        if out_dir and args.save_csv and rows:
            save_transform_csv(rows, out_dir / "transform_summary.csv")

        if out_dir and rows:
            summary = {
                "dataset": dataset, "block": block,
                "method": args.method,
                "transforms": rows,
            }
            (out_dir / "summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )

    if all_rows and args.save_csv:
        global_csv = Path("results/aligned") / "global_transforms.csv"
        global_csv.parent.mkdir(parents=True, exist_ok=True)
        save_transform_csv(all_rows, global_csv)
        print(f"\nGlobal CSV: {global_csv}")

    print(f"\n{sep}")
    print("  Done. Output: results/aligned/{Dataset}/{Block}/")
    print(sep)


if __name__ == "__main__":
    main()
