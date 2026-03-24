"""
run_all_segmentation_methods.py
依次运行三种细胞分割方法（Cellpose / StarDist / Watershed），
对所有 block 进行分割，并保存对比结果。
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

# 添加项目路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from Code.Segmentation.segmentation import (
    segment_nuclei_by_method,
    get_cytoplasm_masks,
    save_nuclei_overlay,
)
from Code.Utils.loader import load_block, DATASETS
from fiji_stitcher.config import load_config

config = load_config()


def list_blocks(dataset: str):
    crop_root = config.crop_root / dataset
    if not crop_root.exists():
        raise FileNotFoundError(f"目录不存在: {crop_root}")
    return sorted([p.name for p in crop_root.iterdir() if p.is_dir()])


def process_block_with_method(dataset: str, block: str, seg_method: str, output_root: Path):
    """对单个 block 运行指定分割方法"""
    print(f"\n  [{seg_method.upper()}] Processing {dataset}/{block}")

    try:
        # 加载 DAPI 图像
        data = load_block(dataset, block, do_preprocess=True)
        dapi = data["cycle1"]["DAPI"]

        # 运行分割
        masks = segment_nuclei_by_method(dapi, method=seg_method)

        # 获取胞质掩膜
        cell_masks, cyto_only_masks = get_cytoplasm_masks(
            masks, expansion_distance=config.expansion_distance
        )

        # 保存掩膜（numpy格式，供后续对比）
        seg_dir = output_root / dataset / block / seg_method
        seg_dir.mkdir(parents=True, exist_ok=True)

        np.save(seg_dir / "nuclei_masks.npy", masks)
        np.save(seg_dir / "cell_masks.npy", cell_masks)
        np.save(seg_dir / "cyto_only_masks.npy", cyto_only_masks)

        # 保存叠加图
        overlay_dir = output_root / "overlays" / dataset / block
        overlay_dir.mkdir(parents=True, exist_ok=True)

        overlay_path = overlay_dir / f"{dataset}_{block}_{seg_method}_nuclei_overlay.tif"
        save_nuclei_overlay(dapi, masks, overlay_path, cell_masks=cell_masks)

        n_cells = int(masks.max())
        print(f"    {seg_method}: {n_cells} cells detected")

        # 保存分割统计信息
        stats = {
            "dataset": dataset,
            "block": block,
            "method": seg_method,
            "n_cells": n_cells,
            "nucleus_area_mean": float(np.mean(masks[masks > 0])) if n_cells > 0 else 0,
        }

        with open(seg_dir / "stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)

        return n_cells, n_cells > 0

    except Exception as e:
        print(f"    [ERROR] {seg_method}: {e}")
        traceback.print_exc()
        return 0, False


def compare_methods(results: dict, output_dir: Path):
    """生成三种方法的对比统计表"""
    rows = []
    for key, data in results.items():
        dataset, block = key
        for method, stats in data.items():
            rows.append({
                "dataset": dataset,
                "block": block,
                "method": method,
                "n_cells": stats.get("n_cells", 0),
                "nucleus_area_mean": stats.get("nucleus_area_mean", 0),
            })

    df = pd.DataFrame(rows)
    csv_path = output_dir / "segmentation_comparison.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n对比表已保存: {csv_path}")
    print(df.to_string(index=False))
    return df


def main():
    parser = argparse.ArgumentParser(description="运行三种分割方法并对比")
    parser.add_argument("--dataset", default=None, help="数据集名称，如 TMAe")
    parser.add_argument("--block", default=None, help="单个 block 名称")
    parser.add_argument("--seg", default="cellpose,stardist,watershed",
                        help="分割方法，逗号分隔 (cellpose/stardist/watershed)")
    args = parser.parse_args()

    methods = [m.strip() for m in args.seg.split(",")]
    output_root = Path("results/segmentation_comparison")
    output_root.mkdir(parents=True, exist_ok=True)

    # 确定要处理的数据集和 block
    if args.dataset and args.block:
        blocks = [(args.dataset, args.block)]
    elif args.dataset:
        blocks = [(args.dataset, b) for b in list_blocks(args.dataset)]
    else:
        blocks = []
        for ds_name in DATASETS:
            for b in list_blocks(ds_name):
                blocks.append((ds_name, b))

    if not blocks:
        print("[ERROR] 没有找到任何 block")
        sys.exit(1)

    print("=" * 60)
    print(f"  Segmentation Comparison  |  Methods: {methods}")
    print(f"  Blocks: {[f'{d}/{b}' for d, b in blocks]}")
    print("=" * 60)

    all_results = {}

    for dataset, block in blocks:
        key = (dataset, block)
        all_results[key] = {}

        print(f"\n{'=' * 60}")
        print(f"  {dataset} / {block}")
        print(f"{'=' * 60}")

        for method in methods:
            n_cells, success = process_block_with_method(
                dataset, block, method, output_root
            )
            all_results[key][method] = {"n_cells": n_cells}

        # 读取保存的统计信息
        for method in methods:
            stats_path = output_root / dataset / block / method / "stats.json"
            if stats_path.exists():
                with open(stats_path, "r", encoding="utf-8") as f:
                    stats = json.load(f)
                    all_results[key][method] = stats

    # 生成对比表
    print("\n" + "=" * 60)
    print("  Segmentation Results Summary")
    print("=" * 60)
    compare_methods(all_results, output_root)

    print(f"\n{'=' * 60}")
    print(f"  Done. Output: {output_root}")
    print("=" * 60)


if __name__ == "__main__":
    main()
