"""
alignment_comparison.py
Compares three alignment methods (phaseCorrelate / ECC / ORB+RANSAC)
on ALL blocks and ALL channels across ALL datasets (TMAe, TMAd).

Alignment pairs:
  - Reference: Cycle1 DAPI (always)
  - Targets  : every non-DAPI channel in every cycle

Outputs:
  - PNG comparison figures to results/alignment_comparison/
  - Aligned TIFF files (per method) to results/alignment_comparison/{method}/
  - Transform parameter table (CSV) to results/alignment_comparison/
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from Code.Analysis.alignment import (
    align_by_shift, align_by_ecc, align_by_orb,
    apply_transform, save_aligned,
)
from Code.Utils.loader import load_block, DATASETS

OUTPUT_DIR = Path("results/alignment_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = [
    ("phaseCorrelate",  align_by_shift),
    ("ECC",              align_by_ecc),
    ("ORB+RANSAC",      align_by_orb),
]

# TIFF subdirectories, one per method
TIFF_DIR = {name: OUTPUT_DIR / name.replace("+", "_").replace(" ", "_")
            for name, _ in METHODS}
for d in TIFF_DIR.values():
    d.mkdir(parents=True, exist_ok=True)


def norm(img: np.ndarray) -> np.ndarray:
    mn, mx = img.min(), img.max()
    if mx <= mn:
        return np.zeros_like(img, dtype=np.float32)
    return ((img - mn) / (mx - mn)).astype(np.float32)


def overlay_rgb(ref: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    """Green=ref, Red=tgt. Yellow=well aligned."""
    return np.stack([norm(tgt), norm(ref), np.zeros_like(ref)], axis=-1)


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return img.astype(np.float32)


def run_comparison(dataset: str, block: str):
    """
    Load one block, align every non-DAPI channel to Cycle1 DAPI.

    Registration is performed on PRE-PROCESSED images (do_preprocess=True)
    so feature detection is robust, but:
      - The transform M is in pixel units (valid for full-resolution)
      - The aligned TIFF is saved from the RAW image (apply_transform)
      - Visualisation uses pre-processed images

    Returns list of row dicts.  A row is produced for every (cycle, channel)
    pair where channel != DAPI.
    """
    try:
        data_raw = load_block(dataset, block, do_preprocess=False)
        data_pp  = load_block(dataset, block, do_preprocess=True)
    except Exception as e:
        print(f"  [SKIP] {dataset}/{block}: {e}")
        return []

    is_multi = (data_raw.get("mode") == "multi_cycle")
    dapi_ref_pp  = to_gray(data_pp["cycle1"]["DAPI"])
    dapi_ref_raw = to_gray(data_raw["cycle1"]["DAPI"])
    ref_shape    = data_raw["cycle1"]["DAPI"].shape[:2]

    rows = []

    # Cycle1 non-DAPI channels
    for ch, raw_img in data_raw["cycle1"].items():
        if ch.upper() == "DAPI":
            continue
        pp_img = data_pp["cycle1"][ch]
        rows.append({
            "dataset": dataset, "block": block,
            "cycle": "Cycle1",
            "channel": ch,
            "_ref_raw": dapi_ref_raw, "_raw_img": to_gray(raw_img),
            "_ref_pp": dapi_ref_pp, "_pp_img": to_gray(pp_img),
            "_ref_shape": ref_shape,
        })

    # Cycle2: all channels (DAPI + non-DAPI)
    if is_multi and "cycle2" in data_raw:
        for ch, raw_img in data_raw["cycle2"].items():
            pp_img = data_pp["cycle2"][ch]
            rows.append({
                "dataset": dataset, "block": block,
                "cycle": "Cycle2",
                "channel": ch,
                "_ref_raw": dapi_ref_raw, "_raw_img": to_gray(raw_img),
                "_ref_pp": dapi_ref_pp, "_pp_img": to_gray(pp_img),
                "_ref_shape": ref_shape,
            })

    if not rows:
        print(f"  [SKIP] {dataset}/{block}: no non-DAPI channels found")
        return rows

    print(f"\n  {dataset}/{block}: {len(rows)} alignment pairs")
    for r in rows:
        print(f"    - {r['cycle']}/{r['channel']}")

    for row in rows:
        for m_name, fn in METHODS:
            try:
                # Compute M using pre-processed images
                aligned_pp, M, shift = fn(row["_ref_pp"], row["_pp_img"])
                row[f"{m_name}_M"] = M
                row[f"{m_name}_dx"] = round(shift[0], 2)
                row[f"{m_name}_dy"] = round(shift[1], 2)
                row[f"{m_name}_ok"] = True
                # Apply M to the raw image for saving
                aligned_raw = apply_transform(row["_raw_img"], M, row["_ref_shape"])
                row[f"{m_name}_aligned"] = aligned_raw
            except Exception as e:
                row[f"{m_name}_aligned"] = None
                row[f"{m_name}_M"] = None
                row[f"{m_name}_dx"] = str(e)
                row[f"{m_name}_dy"] = "-"
                row[f"{m_name}_ok"] = False

    return rows


def save_figure(row, dpi=120):
    """
    Layout: 2 rows x (N+1) cols
      Row 0: grayscale  (Unaligned | phaseCorrelate | ECC | ORB+RANSAC)
      Row 1: overlay    (Green=ref DAPI, Red=target, Yellow=good)
    Visualisation uses pre-processed images; TIFFs are from raw images.
    """
    block_id = row["block"]
    dataset  = row["dataset"]
    cycle    = row["cycle"]
    ch       = row["channel"]

    # Pre-processed images for visual comparison
    ref_pp = row["_ref_pp"]
    raw_pp = row["_pp_img"]
    ref_shape = row["_ref_shape"]

    n = len(METHODS)
    fig, axes = plt.subplots(2, n + 1, figsize=(5 * (n + 1), 10))

    col_labels = ["Unaligned"] + [m for m, _ in METHODS]

    for col, label in enumerate(col_labels):
        ax_g = axes[0, col]
        ax_o = axes[1, col]

        if col == 0:
            # Unaligned (pre-processed, just for visual check)
            ax_g.imshow(norm(raw_pp), cmap="gray")
            ax_g.set_title(f"Unaligned\n({cycle} {ch})", fontsize=10)
            ax_g.axis("off")

            ax_o.imshow(overlay_rgb(ref_pp, raw_pp))
            ax_o.set_title("Red=raw target\nGreen=Cycle1-DAPI ref", fontsize=9)
            ax_o.axis("off")

        else:
            m_name = METHODS[col - 1][0]
            ok  = row.get(f"{m_name}_ok", False)
            aligned = row.get(f"{m_name}_aligned")   # raw-aligned image
            dx  = row.get(f"{m_name}_dx", "-")
            dy  = row.get(f"{m_name}_dy", "-")

            if not ok or aligned is None:
                ax_g.text(0.5, 0.5, "Failed", ha="center", va="center", fontsize=12)
                ax_g.axis("off")
                ax_o.axis("off")
                ax_g.set_title(f"{m_name}\nFailed", fontsize=10)
                continue

            # Grayscale: raw-aligned image (uint16)
            ax_g.imshow(norm(aligned), cmap="gray")
            dx_s = f"dx={dx}" if isinstance(dx, float) else str(dx)
            dy_s = f"dy={dy}" if isinstance(dy, float) else str(dy)
            ax_g.set_title(f"{m_name}\n{dx_s}, {dy_s}", fontsize=10)
            ax_g.axis("off")

            # Overlay: ref_pp vs aligned (both uint16)
            ax_o.imshow(overlay_rgb(ref_pp.astype(np.float32),
                                    aligned.astype(np.float32)))
            ax_o.set_title("Red=aligned target\nGreen=Cycle1-DAPI ref", fontsize=9)
            ax_o.axis("off")

    fig.suptitle(
        f"Alignment Comparison -- {dataset}/{block_id} | {cycle} / {ch}\n"
        f"(Green=Cycle1-DAPI ref, Red=target, Yellow=good alignment)",
        fontsize=12, y=0.99
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    # Filename: {BlockID}_{Dataset}_cycle{N}_{Channel}_aligned.tif
    cycle_label = cycle.lower()   # "cycle1" or "cycle2"
    safe = f"{block_id}_{dataset}_{cycle_label}_{ch}".replace("/", "_")
    out_path = OUTPUT_DIR / f"{safe}_alignment_comparison.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"    PNG: {out_path.name}")

    # Save raw-aligned TIFF per method
    for m_name, _ in METHODS:
        ok  = row.get(f"{m_name}_ok", False)
        aligned = row.get(f"{m_name}_aligned")
        if not ok or aligned is None:
            continue
        tiff_sub = TIFF_DIR[m_name]
        tiff_path = tiff_sub / f"{safe}_aligned.tif"
        save_aligned(aligned, tiff_path)
        print(f"    TIFF: {tiff_path.relative_to(OUTPUT_DIR)}")


def print_table(all_rows):
    if not all_rows:
        return
    cw = 12
    hsep = "-" * (8 + 6 + 8 + 8 + (len(METHODS) * 2 * cw + 4))
    hdr = f"{'Dataset':<8} {'Block':<6} {'Cycle':<8} {'Channel':<8}"
    for m, _ in METHODS:
        hdr += f" {m+'_dx':>{cw}} {m+'_dy':>{cw}}"
    print("\n" + hsep)
    print(hdr)
    print(hsep)
    for row in all_rows:
        line = (f"{row['dataset']:<8} {row['block']:<6} "
                f"{row['cycle']:<8} {row['channel']:<8}")
        for m, _ in METHODS:
            dx = row.get(f"{m}_dx", "-")
            dy = row.get(f"{m}_dy", "-")
            line += f" {str(dx):>{cw}} {str(dy):>{cw}}"
        print(line)
    print(hsep)


# ── Main ──────────────────────────────────────────────────────────────────────
print("=" * 60)
print("Alignment Methods Comparison -- All Blocks, All Channels")
print("=" * 60)

all_rows = []

for dataset in DATASETS:
    print(f"\nDataset: {dataset}")

    crop_root = Path("/results/crop")
    dataset_crop = crop_root / dataset
    if not dataset_crop.exists():
        print(f"  [SKIP] directory not found: {dataset_crop}")
        continue

    block_names = [
        d.name for d in dataset_crop.iterdir()
        if d.is_dir() and d.name not in ("logs", "log")
    ]
    if not block_names:
        print(f"  [SKIP] no blocks found")
        continue

    print(f"  Blocks: {block_names}")

    for block in sorted(block_names):
        rows = run_comparison(dataset, block)
        all_rows.extend(rows)

if not all_rows:
    print("No data found.")
else:
    print_table(all_rows)

    # Global CSV
    csv_lines = ["dataset,block,cycle,channel"]
    for m, _ in METHODS:
        csv_lines[0] += f",{m}_dx,{m}_dy,{m}_status"
    for row in all_rows:
        parts = [row["dataset"], row["block"], row["cycle"], row["channel"]]
        for m, _ in METHODS:
            dx = row.get(f"{m}_dx", "-")
            dy = row.get(f"{m}_dy", "-")
            ok = row.get(f"{m}_ok", False)
            parts += [str(dx), str(dy), "ok" if ok else "failed"]
        csv_lines.append(",".join(parts))
    csv_path = OUTPUT_DIR / "transforms.csv"
    csv_path.write_text("\n".join(csv_lines), encoding="utf-8")
    print(f"\nCSV saved: {csv_path}")

    print(f"\nGenerating {len(all_rows)} comparison figures ...")
    for row in all_rows:
        save_figure(row)
    print(f"\nAll output: {OUTPUT_DIR.resolve()}")
