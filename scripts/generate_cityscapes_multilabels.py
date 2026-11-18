#!/usr/bin/env python3
"""
Generate 11-class multi-label CSV files from Cityscapes segmentation annotations.

This script converts Cityscapes pixel-level semantic segmentation masks into
image-level multi-label binary vectors for the 11 categories used by DDA-MLIC
(excludes the 8 categories that appear in virtually every image).

The 11 categories (matching DDA-MLIC exactly):
    person, car, fence, traffic_light, truck, traffic_sign,
    bus, motorcycle, rider, train, bicycle

Excluded (omnipresent) categories:
    road, sidewalk, building, wall, sky, vegetation, terrain, pole

Usage:
    python scripts/generate_cityscapes_multilabels.py \\
        --cityscapes_root /path/to/CITYSCAPES \\
        --foggy_root /path/to/FOGGY_CITYSCAPES \\
        --splits train val

Output:
    <cityscapes_root>/multilabels/train.csv
    <cityscapes_root>/multilabels/val.csv
    <foggy_root>/multilabels/train.csv
    <foggy_root>/multilabels/val.csv

Cityscapes data structure expected:
    <cityscapes_root>/
        leftImg8bit/
            train/<city>/<city>_<frame>_<seq>_leftImg8bit.png
            val/<city>/...
        gtFine/
            train/<city>/<city>_<frame>_<seq>_gtFine_labelIds.png
            val/<city>/...

    <foggy_root>/
        leftImg8bit_foggy/
            train/<city>/<city>_<frame>_<seq>_leftImg8bit_foggy_beta_0.02.png
            val/<city>/...
"""

import os
import argparse
import csv
import glob
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


# -------------------------------------------------------------------------
# Cityscapes label ID → 11-class name mapping
# Based on the official Cityscapes label definitions:
# https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py
# -------------------------------------------------------------------------
# Label IDs for the 11 chosen classes
LABEL_ID_TO_CLASS = {
    24: 'person',
    25: 'rider',
    26: 'car',
    27: 'truck',
    28: 'bus',
    31: 'train',
    32: 'motorcycle',
    33: 'bicycle',
    # Infrastructure classes present in Cityscapes
    13: 'fence',        # fence label ID
    19: 'traffic_light',
    20: 'traffic_sign',
}

# Ordered list of 11 classes (column order in the CSV)
CLASSES_11 = [
    'person', 'car', 'fence', 'traffic_light', 'truck',
    'traffic_sign', 'bus', 'motorcycle', 'rider', 'train', 'bicycle'
]


def get_image_level_labels(mask_path: str) -> np.ndarray:
    """
    Read a Cityscapes gtFine_labelIds mask and return a binary vector
    of length 11 indicating which of the 11 classes are present.

    Parameters
    ----------
    mask_path : str
        Path to a *_gtFine_labelIds.png file.

    Returns
    -------
    np.ndarray of shape (11,) with values in {0, 1}.
    """
    mask = np.array(Image.open(mask_path))
    label_vector = np.zeros(11, dtype=np.float32)

    for label_id, class_name in LABEL_ID_TO_CLASS.items():
        if np.any(mask == label_id):
            class_idx = CLASSES_11.index(class_name)
            label_vector[class_idx] = 1.0

    return label_vector


def process_cityscapes_split(
    cityscapes_root: str,
    split: str,
    output_csv: str,
    img_subdir: str = 'leftImg8bit',
    img_suffix: str = '_leftImg8bit.png',
) -> int:
    """
    Process one split (train or val) of Cityscapes.

    Parameters
    ----------
    cityscapes_root : str
        Root directory of the Cityscapes dataset.
    split : str
        'train' or 'val'.
    output_csv : str
        Path to write the output CSV.
    img_subdir : str
        Subdirectory under cityscapes_root that contains images
        (default 'leftImg8bit' for Cityscapes; use 'leftImg8bit_foggy' for Foggy).
    img_suffix : str
        Filename suffix for images.

    Returns
    -------
    int : number of images written to CSV.
    """
    gt_dir = os.path.join(cityscapes_root, 'gtFine', split)
    img_dir = os.path.join(cityscapes_root, img_subdir, split)

    if not os.path.isdir(gt_dir):
        raise FileNotFoundError(
            f"Ground-truth directory not found: {gt_dir}\n"
            f"Make sure Cityscapes gtFine is extracted under {cityscapes_root}/gtFine/"
        )
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(
            f"Image directory not found: {img_dir}\n"
            f"Make sure the image split '{split}' is extracted under {cityscapes_root}/{img_subdir}/"
        )

    # Find all label mask files
    mask_paths = sorted(glob.glob(os.path.join(gt_dir, '*', '*_gtFine_labelIds.png')))
    if len(mask_paths) == 0:
        raise RuntimeError(f"No *_gtFine_labelIds.png files found under {gt_dir}")

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    written = 0
    skipped = 0

    with open(output_csv, 'w', newline='') as csvfile:
        fieldnames = ['image_path'] + CLASSES_11
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for mask_path in tqdm(mask_paths, desc=f"  {split}", unit='img'):
            # Derive the corresponding image path from the mask path
            # Mask: <city>/<city>_<frame>_<seq>_gtFine_labelIds.png
            # Image: <city>/<city>_<frame>_<seq>{img_suffix}
            city_dir = os.path.dirname(mask_path)
            city_name = os.path.basename(city_dir)
            mask_basename = os.path.basename(mask_path)

            # stem: <city>_<frame>_<seq>_gtFine_labelIds
            stem = mask_basename.replace('_gtFine_labelIds.png', '')

            # Handle both regular and foggy variants
            if img_suffix == '_leftImg8bit.png':
                img_basename = stem + '_leftImg8bit.png'
            else:
                # Foggy Cityscapes: files are named *_leftImg8bit_foggy_beta_0.02.png
                # Try beta values in order of preference
                img_basename = None
                for beta in ['0.02', '0.01', '0.005']:
                    candidate = stem + f'_leftImg8bit_foggy_beta_{beta}.png'
                    candidate_path = os.path.join(img_dir, city_name, candidate)
                    if os.path.exists(candidate_path):
                        img_basename = candidate
                        break
                if img_basename is None:
                    # Fallback: glob for any foggy file matching the stem
                    candidates = glob.glob(os.path.join(img_dir, city_name, stem + '_leftImg8bit_foggy_*.png'))
                    if candidates:
                        img_basename = os.path.basename(sorted(candidates)[0])
                    else:
                        skipped += 1
                        continue

            img_path = os.path.join(img_dir, city_name, img_basename)

            if not os.path.exists(img_path):
                skipped += 1
                continue

            # Compute image-level labels from mask
            label_vec = get_image_level_labels(mask_path)

            row = {'image_path': img_path}
            for cls, val in zip(CLASSES_11, label_vec):
                row[cls] = int(val)
            writer.writerow(row)
            written += 1

    if skipped > 0:
        print(f"  WARNING: skipped {skipped} images (image files not found)")

    return written


def process_foggy_cityscapes_split(
    cityscapes_gt_root: str,
    foggy_root: str,
    split: str,
    output_csv: str,
) -> int:
    """
    Process one split of Foggy Cityscapes.
    Uses the Cityscapes ground-truth masks (Foggy doesn't have its own GT)
    but points image paths to the foggy images.

    Parameters
    ----------
    cityscapes_gt_root : str
        Root of the original Cityscapes (for gtFine labels).
    foggy_root : str
        Root of the Foggy Cityscapes dataset (for leftImg8bit_foggy images).
    split : str
        'train' or 'val'.
    output_csv : str
        Output CSV path.
    """
    gt_dir = os.path.join(cityscapes_gt_root, 'gtFine', split)
    img_dir = os.path.join(foggy_root, 'leftImg8bit_foggy', split)

    if not os.path.isdir(gt_dir):
        raise FileNotFoundError(
            f"Cityscapes gtFine directory not found: {gt_dir}\n"
            f"Foggy Cityscapes uses the original Cityscapes ground-truth labels.\n"
            f"Please set --cityscapes_root to the original Cityscapes root."
        )
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(
            f"Foggy Cityscapes image directory not found: {img_dir}\n"
            f"Expected structure: {foggy_root}/leftImg8bit_foggy/{split}/<city>/..."
        )

    mask_paths = sorted(glob.glob(os.path.join(gt_dir, '*', '*_gtFine_labelIds.png')))
    if len(mask_paths) == 0:
        raise RuntimeError(f"No *_gtFine_labelIds.png files found under {gt_dir}")

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    written = 0
    skipped = 0

    with open(output_csv, 'w', newline='') as csvfile:
        fieldnames = ['image_path'] + CLASSES_11
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for mask_path in tqdm(mask_paths, desc=f"  foggy/{split}", unit='img'):
            city_dir = os.path.dirname(mask_path)
            city_name = os.path.basename(city_dir)
            mask_basename = os.path.basename(mask_path)
            stem = mask_basename.replace('_gtFine_labelIds.png', '')

            # Try to find corresponding foggy image (prefer beta=0.02)
            img_path = None
            for beta in ['0.02', '0.01', '0.005']:
                candidate = os.path.join(
                    img_dir, city_name,
                    f"{stem}_leftImg8bit_foggy_beta_{beta}.png"
                )
                if os.path.exists(candidate):
                    img_path = candidate
                    break

            if img_path is None:
                # Glob fallback
                candidates = glob.glob(
                    os.path.join(img_dir, city_name, f"{stem}_leftImg8bit_foggy_*.png")
                )
                if candidates:
                    img_path = sorted(candidates)[0]
                else:
                    skipped += 1
                    continue

            label_vec = get_image_level_labels(mask_path)

            row = {'image_path': img_path}
            for cls, val in zip(CLASSES_11, label_vec):
                row[cls] = int(val)
            writer.writerow(row)
            written += 1

    if skipped > 0:
        print(f"  WARNING: skipped {skipped} foggy images (files not found)")

    return written


def main():
    parser = argparse.ArgumentParser(
        description='Generate 11-class multi-label CSVs from Cityscapes segmentation masks.'
    )
    parser.add_argument(
        '--cityscapes_root', type=str, required=True,
        help='Root directory of Cityscapes (contains leftImg8bit/ and gtFine/)'
    )
    parser.add_argument(
        '--foggy_root', type=str, default=None,
        help='Root directory of Foggy Cityscapes (contains leftImg8bit_foggy/). '
             'Foggy Cityscapes uses Cityscapes gtFine labels, so --cityscapes_root '
             'is still needed for the GT masks. If not provided, only Cityscapes CSVs are generated.'
    )
    parser.add_argument(
        '--splits', type=str, nargs='+', default=['train', 'val'],
        choices=['train', 'val'],
        help='Which dataset splits to process (default: train val)'
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Cityscapes Multi-Label CSV Generator")
    print(f"11 classes: {CLASSES_11}")
    print("=" * 60)

    # --- Process Cityscapes ---
    print(f"\n[1/2] Processing Cityscapes at: {args.cityscapes_root}")
    total_cityscapes = 0
    for split in args.splits:
        out_csv = os.path.join(args.cityscapes_root, 'multilabels', f'{split}.csv')
        print(f"\n  Split: {split} -> {out_csv}")
        n = process_cityscapes_split(
            cityscapes_root=args.cityscapes_root,
            split=split,
            output_csv=out_csv,
            img_subdir='leftImg8bit',
            img_suffix='_leftImg8bit.png',
        )
        print(f"  ✓ Written {n} images to {out_csv}")
        total_cityscapes += n

    print(f"\n  Total Cityscapes images: {total_cityscapes}")

    # --- Process Foggy Cityscapes ---
    if args.foggy_root is not None:
        print(f"\n[2/2] Processing Foggy Cityscapes at: {args.foggy_root}")
        print(f"      (Using gtFine labels from: {args.cityscapes_root})")
        total_foggy = 0
        for split in args.splits:
            out_csv = os.path.join(args.foggy_root, 'multilabels', f'{split}.csv')
            print(f"\n  Split: {split} -> {out_csv}")
            n = process_foggy_cityscapes_split(
                cityscapes_gt_root=args.cityscapes_root,
                foggy_root=args.foggy_root,
                split=split,
                output_csv=out_csv,
            )
            print(f"  ✓ Written {n} images to {out_csv}")
            total_foggy += n

        print(f"\n  Total Foggy Cityscapes images: {total_foggy}")
    else:
        print("\n[2/2] Skipping Foggy Cityscapes (--foggy_root not provided)")

    print("\n" + "=" * 60)
    print("Done! Next steps:")
    print("  1. Run verify_cityscapes_labels.py to visually check the labels.")
    print("  2. Use dataset names 'cityscapes' and 'foggy_cityscapes' in your")
    print("     pipeline scripts with --num_classes 11.")
    print("=" * 60)


if __name__ == '__main__':
    main()
