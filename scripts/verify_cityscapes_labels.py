"""
verify_cityscapes_labels.py
===========================
Visual verification of the generated Cityscapes / Foggy Cityscapes
11-class multi-label CSV files.

For each dataset (Cityscapes and optionally Foggy Cityscapes):
  - Loads the train and val CSV files
  - Prints a summary: total images, per-class counts and frequencies
  - Saves a grid of N sample images with their multi-label annotations
    rendered as colored overlaid text, so you can visually confirm correctness

Output:
    ./samples_cityscapes/
        cityscapes_train_grid.jpg   — grid of 12 Cityscapes training samples
        cityscapes_val_grid.jpg     — grid of 12 Cityscapes val samples
        foggy_train_grid.jpg        — grid of 12 Foggy Cityscapes training samples
        foggy_val_grid.jpg          — grid of 12 Foggy Cityscapes val samples
        summary.txt                 — full statistics

Usage:
    python verify_cityscapes_labels.py \\
        --cityscapes_root /path/to/CITYSCAPES \\
        [--foggy_root /path/to/FOGGY_CITYSCAPES] \\
        [--n_samples 12] \\
        [--output_dir ./samples_cityscapes]
"""

import os
import sys
import csv
import argparse
import shutil
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# -------------------------------------------------------------------------
CLASSES_11 = [
    'person', 'car', 'fence', 'traffic_light', 'truck',
    'traffic_sign', 'bus', 'motorcycle', 'rider', 'train', 'bicycle'
]

# Vivid colors per class for overlay text
CLASS_COLORS = [
    (255, 80, 80),    # person — red
    (80, 160, 255),   # car — blue
    (180, 180, 0),    # fence — dark yellow
    (255, 200, 0),    # traffic_light — amber
    (0, 200, 100),    # truck — green
    (200, 0, 200),    # traffic_sign — magenta
    (0, 180, 200),    # bus — cyan
    (255, 140, 0),    # motorcycle — orange
    (255, 60, 200),   # rider — pink
    (0, 80, 220),     # train — navy blue
    (100, 220, 0),    # bicycle — lime
]
# -------------------------------------------------------------------------


def load_csv(csv_path: str):
    """Load a multilabels CSV and return a list of (img_path, label_array) tuples."""
    samples = []
    if not os.path.exists(csv_path):
        return samples
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_path = row['image_path']
            labels = np.array([float(row[cls]) for cls in CLASSES_11], dtype=np.float32)
            samples.append((img_path, labels))
    return samples


def print_statistics(samples, dataset_name: str, split: str, out_file):
    """Print and write per-class frequency statistics."""
    n = len(samples)
    lines = []
    lines.append(f"\n{'='*60}")
    lines.append(f"  {dataset_name} | {split} split | {n} images")
    lines.append(f"{'='*60}")

    if n == 0:
        lines.append("  No images found.")
    else:
        all_labels = np.stack([s[1] for s in samples], axis=0)  # (N, 11)
        counts = all_labels.sum(axis=0)
        lines.append(f"  {'Class':<20} {'Count':>8} {'Freq (%)':>10}")
        lines.append(f"  {'-'*40}")
        for cls, cnt in zip(CLASSES_11, counts):
            lines.append(f"  {cls:<20} {int(cnt):>8} {100*cnt/n:>9.1f}%")
        lines.append(f"  {'-'*40}")
        lines.append(f"  Avg labels/image: {all_labels.sum(axis=1).mean():.2f}")

    text = '\n'.join(lines)
    print(text)
    out_file.write(text + '\n')


def make_sample_grid(samples, dataset_name: str, split: str, n_samples: int, output_path: str):
    """
    Pick n_samples images at random, open them, overlay the class labels as
    colored text, and save a grid image.
    """
    if len(samples) == 0:
        print(f"  Skipping grid for {dataset_name}/{split}: no samples.")
        return

    rng = random.Random(42)
    chosen = rng.sample(samples, min(n_samples, len(samples)))

    THUMB_W, THUMB_H = 320, 200
    PAD = 4
    COLS = 4
    ROWS = (len(chosen) + COLS - 1) // COLS

    grid_w = COLS * (THUMB_W + PAD) + PAD
    grid_h = ROWS * (THUMB_H + 40 + PAD) + PAD  # +40 for label text row
    grid = Image.new('RGB', (grid_w, grid_h), color=(30, 30, 30))

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 11)
        small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 10)
    except (IOError, OSError):
        font = ImageFont.load_default()
        small_font = font

    for i, (img_path, labels) in enumerate(chosen):
        row_i = i // COLS
        col_i = i % COLS
        x = PAD + col_i * (THUMB_W + PAD)
        y = PAD + row_i * (THUMB_H + 40 + PAD)

        # Load and thumbnail the image
        if os.path.exists(img_path):
            img = Image.open(img_path).convert('RGB')
            img.thumbnail((THUMB_W, THUMB_H), Image.LANCZOS)
        else:
            img = Image.new('RGB', (THUMB_W, THUMB_H), (80, 80, 80))

        # Centre image in its cell
        thumb_x = x + (THUMB_W - img.width) // 2
        thumb_y = y + (THUMB_H - img.height) // 2
        grid.paste(img, (thumb_x, thumb_y))

        # Draw class label pills below the image
        draw = ImageDraw.Draw(grid)
        present_classes = [(cls, CLASSES_11.index(cls)) for cls in CLASSES_11 if labels[CLASSES_11.index(cls)] == 1.0]
        label_y = y + THUMB_H + 2
        cur_x = x

        for cls, cls_idx in present_classes:
            color = CLASS_COLORS[cls_idx]
            # Draw pill background
            text_w = len(cls) * 6 + 4
            if cur_x + text_w > x + THUMB_W:
                label_y += 14
                cur_x = x
            draw.rectangle([cur_x, label_y, cur_x + text_w, label_y + 13], fill=color)
            draw.text((cur_x + 2, label_y + 1), cls, fill=(255, 255, 255), font=small_font)
            cur_x += text_w + 2

        # Draw filename at top
        fname = os.path.basename(img_path)[:30]
        draw.text((x + 2, y + 2), fname, fill=(255, 255, 80), font=small_font)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    grid.save(output_path, quality=92)
    print(f"  Saved grid → {output_path}")


def verify_dataset(root: str, name: str, splits: list, n_samples: int, output_dir: str, summary_file):
    """Verify one dataset (Cityscapes or Foggy Cityscapes)."""
    print(f"\n{'#'*60}")
    print(f"  Dataset: {name}")
    print(f"  Root: {root}")
    print(f"{'#'*60}")

    for split in splits:
        csv_path = os.path.join(root, 'multilabels', f'{split}.csv')
        samples = load_csv(csv_path)
        print_statistics(samples, name, split, summary_file)

        # Also copy 3 random raw images for manual inspection
        rng = random.Random(42)
        chosen = rng.sample(samples, min(3, len(samples)))
        for img_path, labels in chosen:
            if os.path.exists(img_path):
                present = [CLASSES_11[i] for i, v in enumerate(labels) if v == 1.0]
                dest_name = f"{name}_{split}_{os.path.basename(img_path)}"
                dest_path = os.path.join(output_dir, 'raw', dest_name)
                os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                shutil.copy(img_path, dest_path)
                print(f"  Raw copy: {dest_path}")
                print(f"     Labels: {present}")

        # Make visual grid
        grid_path = os.path.join(output_dir, f"{name.lower().replace(' ', '_')}_{split}_grid.jpg")
        make_sample_grid(samples, name, split, n_samples, grid_path)


def main():
    parser = argparse.ArgumentParser(
        description='Visual verification of Cityscapes 11-class multi-label CSV files.'
    )
    parser.add_argument(
        '--cityscapes_root', type=str,
        default=os.environ.get('MPACT_DATA_ROOT', './data'),
        help='Root directory of Cityscapes (must contain multilabels/train.csv and multilabels/val.csv)'
    )
    parser.add_argument(
        '--foggy_root', type=str,
        default=None,
        help='Root directory of Foggy Cityscapes (optional)'
    )
    parser.add_argument(
        '--splits', nargs='+', default=['train', 'val'],
        help='Which splits to verify'
    )
    parser.add_argument(
        '--n_samples', type=int, default=12,
        help='Number of sample images to include in each grid (default: 12)'
    )
    parser.add_argument(
        '--output_dir', type=str, default='./samples_cityscapes',
        help='Output directory for grids and summary'
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    summary_path = os.path.join(args.output_dir, 'summary.txt')

    with open(summary_path, 'w') as summary_file:
        summary_file.write("Cityscapes Multi-Label Verification Summary\n")
        summary_file.write("=" * 60 + "\n")
        summary_file.write(f"Classes: {CLASSES_11}\n")

        # --- Cityscapes ---
        verify_dataset(
            root=args.cityscapes_root,
            name='Cityscapes',
            splits=args.splits,
            n_samples=args.n_samples,
            output_dir=args.output_dir,
            summary_file=summary_file,
        )

        # --- Foggy Cityscapes ---
        if args.foggy_root is not None:
            verify_dataset(
                root=args.foggy_root,
                name='Foggy_Cityscapes',
                splits=args.splits,
                n_samples=args.n_samples,
                output_dir=args.output_dir,
                summary_file=summary_file,
            )
        else:
            print("\n  Skipping Foggy Cityscapes (--foggy_root not provided).")

    print(f"\n{'='*60}")
    print(f"  Summary written to: {summary_path}")
    print(f"  Output directory:   {args.output_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
