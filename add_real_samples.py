"""
Append crops from a real-world photo into dataset/<digit>/ so you can retrain.

Example (ground truth for image.png is 748):
  uv run python add_real_samples.py image.png --digits 748

Uses the same blob segmentation + preprocessing as predict_multi.py.
"""

import argparse
import os
import cv2

from predict_multi import (
    remove_horizontal_lines,
    extract_digit_rois_largest_blobs,
    extract_digit_rois_grid_gaps,
    extract_digit_patch_like_dataset,
)

DATASET_DIR = "dataset"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image", help="Photo with handwritten digits (e.g. image.png)")
    p.add_argument(
        "--digits",
        required=True,
        help="Ground-truth digits left-to-right, e.g. 748",
    )
    p.add_argument(
        "--layout",
        choices=("blobs", "grid"),
        default="blobs",
        help="blobs = k largest components (default); grid = gap-based columns",
    )
    args = p.parse_args()

    labels = [int(c) for c in args.digits.strip() if c.isdigit()]
    if not labels:
        raise SystemExit("No digits in --digits")
    for d in labels:
        if d < 0 or d > 9:
            raise SystemExit("Each character must be 0-9")

    gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit(f"Could not read {args.image}")
    gray = remove_horizontal_lines(gray, kernel_divisor=15, min_kernel=25)

    if args.layout == "blobs":
        rois = extract_digit_rois_largest_blobs(gray, k=len(labels))
    else:
        rois = extract_digit_rois_grid_gaps(gray, n_columns=len(labels))

    if len(rois) != len(labels):
        raise SystemExit(
            f"Found {len(rois)} regions but --digits has {len(labels)} labels. "
            "Try --layout grid or fix the image."
        )

    for (crop, _box), lab in zip(rois, labels):
        patch = extract_digit_patch_like_dataset(crop)
        out_dir = os.path.join(DATASET_DIR, str(lab))
        os.makedirs(out_dir, exist_ok=True)
        n = 1 + len(
            [f for f in os.listdir(out_dir) if f.lower().endswith(".png")]
        )
        out = os.path.join(out_dir, f"real_{n:03d}.png")
        cv2.imwrite(out, patch)
        print("Saved", out)

    print("Done. Retrain with: uv run python train.py")


if __name__ == "__main__":
    main()
