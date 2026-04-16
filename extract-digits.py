import os
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_PATH = os.path.join(BASE_DIR, "data.jpg")  # change if needed
OUTPUT_DIR = "dataset"
TARGET_SIZE = 64  # save each digit as 64x64
MIN_DIGIT_AREA = 40
EXPECTED_ROWS = 10
EXPECTED_DIGITS_PER_ROW = 3

# Row order top -> bottom
# 0 means Nepali digit ०, 1 means १, etc.
ROW_TO_LABEL = {
    0: "0",
    1: "1",
    2: "2",
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9",
}

# ====================


def ensure_dirs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for i in range(10):
        os.makedirs(os.path.join(OUTPUT_DIR, str(i)), exist_ok=True)


def resize_with_padding(img, size=64):
    h, w = img.shape[:2]
    scale = min((size - 8) / max(w, 1), (size - 8) / max(h, 1))
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((size, size), dtype=np.uint8)
    x = (size - new_w) // 2
    y = (size - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas


def merge_close_ranges(ranges, min_gap=12):
    if not ranges:
        return []

    ranges = sorted(ranges, key=lambda x: x[0])
    merged = [list(ranges[0])]

    for start, end in ranges[1:]:
        if start - merged[-1][1] <= min_gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    return [(a, b) for a, b in merged]


def find_writing_bands(binary_inv):
    """
    Find row regions containing handwritten digits.
    binary_inv: white digits/ink on black background
    """
    # Horizontal projection: how much white ink exists in each row
    row_sum = np.sum(binary_inv > 0, axis=1)

    # Smooth the projection
    kernel_size = 25
    smooth = np.convolve(row_sum, np.ones(kernel_size) / kernel_size, mode="same")

    # Threshold for rows with actual ink
    threshold = max(10, np.max(smooth) * 0.18)
    active = smooth > threshold

    bands = []
    in_band = False
    start = 0

    for i, val in enumerate(active):
        if val and not in_band:
            start = i
            in_band = True
        elif not val and in_band:
            end = i
            if end - start > 15:
                bands.append((start, end))
            in_band = False

    if in_band:
        bands.append((start, len(active) - 1))

    bands = merge_close_ranges(bands, min_gap=15)

    # Keep only meaningful bands
    filtered = []
    for y1, y2 in bands:
        if (y2 - y1) > 20:
            filtered.append((y1, y2))

    return filtered


def remove_horizontal_lines(gray_img, kernel_divisor=15, min_kernel=25):
    """
    Remove long horizontal ruling lines while preserving digit strokes.
    Returns a grayscale image.
    """
    _, th_inv = cv2.threshold(
        gray_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    k = max(min_kernel, gray_img.shape[1] // kernel_divisor)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1))
    lines = cv2.morphologyEx(th_inv, cv2.MORPH_OPEN, h_kernel)
    cleaned_inv = cv2.subtract(th_inv, lines)
    cleaned = 255 - cleaned_inv
    return cleaned


def estimate_row_windows(binary_inv, expected_rows=10):
    """
    Estimate row windows by taking the global handwritten region and splitting it
    into equally sized rows. This is robust for worksheet-like layouts.
    """
    row_sum = np.sum(binary_inv > 0, axis=1)
    active = np.where(row_sum > max(8, np.max(row_sum) * 0.05))[0]
    if len(active) == 0:
        h = binary_inv.shape[0]
        step = h / expected_rows
        return [(int(i * step), int((i + 1) * step)) for i in range(expected_rows)]

    y_top = int(active[0])
    y_bottom = int(active[-1])
    total_h = max(1, y_bottom - y_top + 1)
    row_h = total_h / expected_rows

    rows = []
    for i in range(expected_rows):
        y1 = int(y_top + i * row_h)
        y2 = int(y_top + (i + 1) * row_h)
        rows.append((max(0, y1), min(binary_inv.shape[0], y2)))
    return rows


def select_expected_bands(bands, binary_inv, expected_rows=10):
    """
    Keep exactly expected_rows bands by prioritizing bands with more ink.
    This removes thin/noisy extra bands that appear between true rows.
    """
    if len(bands) <= expected_rows:
        return bands

    scored = []
    for y1, y2 in bands:
        roi = binary_inv[y1:y2, :]
        ink_score = int(np.sum(roi > 0))
        scored.append((ink_score, y1, y2))

    # Keep rows with strongest handwriting signal, then restore top->bottom order.
    top = sorted(scored, key=lambda x: x[0], reverse=True)[:expected_rows]
    top = sorted(top, key=lambda x: x[1])
    return [(y1, y2) for _, y1, y2 in top]


def extract_digit_from_cell(cell_img):
    """
    Extract the strongest digit-like component from one cell.
    Returns a 64x64 image or None if no meaningful ink was found.
    """
    cell_clean = remove_horizontal_lines(cell_img, kernel_divisor=5, min_kernel=12)
    _, th = cv2.threshold(
        cell_clean, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
    if num_labels <= 1:
        return resize_with_padding(th, TARGET_SIZE)

    H, W = th.shape
    best = None
    best_area = 0
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        if area < 8:
            continue
        if h < 4 or w < 2:
            continue
        if h > H * 0.98 and w > W * 0.98:
            continue
        if area > best_area:
            best_area = area
            best = (x, y, w, h)

    if best is None:
        # Fallback to any non-zero pixel bbox for faint strokes.
        ys, xs = np.where(th > 0)
        if len(xs) == 0 or len(ys) == 0:
            return resize_with_padding(th, TARGET_SIZE)
        x = int(np.min(xs))
        y = int(np.min(ys))
        w = int(np.max(xs) - x + 1)
        h = int(np.max(ys) - y + 1)
        best = (x, y, w, h)

    x, y, w, h = best
    pad = 5
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(W, x + w + pad)
    y2 = min(H, y + h + pad)
    digit = th[y1:y2, x1:x2]
    return resize_with_padding(digit, TARGET_SIZE)


def extract_digits_from_band(band_img, debug_prefix=None):
    """
    Given a cropped row/band image, extract individual digit components.
    Returns list of digit images sorted left-to-right.
    """
    # Threshold band again
    band_clean = remove_horizontal_lines(band_img, kernel_divisor=6, min_kernel=15)
    _, th = cv2.threshold(
        band_clean, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Remove tiny noise
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)

    digit_boxes = []
    H, W = th.shape

    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        if area < MIN_DIGIT_AREA:
            continue
        if h < 8 or w < 3:
            continue

        # Ignore huge accidental components
        if h > H * 0.95 and w > W * 0.95:
            continue

        digit_boxes.append((x, y, w, h, area))

    # Sort left to right
    digit_boxes = sorted(digit_boxes, key=lambda b: b[0])

    digit_images = []
    for idx, (x, y, w, h, area) in enumerate(digit_boxes):
        pad = 6
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(W, x + w + pad)
        y2 = min(H, y + h + pad)

        digit = th[y1:y2, x1:x2]
        digit = resize_with_padding(digit, TARGET_SIZE)
        digit_images.append(digit)

    # Fallback: this sheet has 3 digits per row; split into 3 cells if needed.
    if len(digit_images) != EXPECTED_DIGITS_PER_ROW:
        digit_images = []
        digit_boxes = []
        H, W = band_clean.shape
        cell_w = W // EXPECTED_DIGITS_PER_ROW
        for i in range(EXPECTED_DIGITS_PER_ROW):
            x1 = i * cell_w
            x2 = W if i == EXPECTED_DIGITS_PER_ROW - 1 else (i + 1) * cell_w
            cell = band_clean[:, x1:x2]
            digit = extract_digit_from_cell(cell)
            digit_images.append(digit)
            digit_boxes.append((x1, 0, x2 - x1, H, 0))

    return digit_images, digit_boxes


def main():
    ensure_dirs()

    img = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {IMAGE_PATH}")

    # Remove ruled lines first, then blur for stable thresholding.
    img_no_lines = remove_horizontal_lines(img, kernel_divisor=15, min_kernel=25)
    blur = cv2.GaussianBlur(img_no_lines, (5, 5), 0)

    # Inverted threshold: handwriting becomes white, background black
    _, binary_inv = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Find row windows from overall writing region (stable for fixed 10-row sheets).
    bands = estimate_row_windows(binary_inv, expected_rows=EXPECTED_ROWS)

    print(f"Detected writing bands: {len(bands)}")
    for i, (y1, y2) in enumerate(bands):
        print(f"Band {i}: y={y1} to {y2}")

    if len(bands) != EXPECTED_ROWS:
        print("\nWarning:")
        print(f"Expected {EXPECTED_ROWS} rows, but found {len(bands)}.")
        print("You may need to adjust preprocessing parameters.")

    saved_count = {str(i): 0 for i in range(10)}

    for row_idx, (y1, y2) in enumerate(bands):
        if row_idx not in ROW_TO_LABEL:
            print(f"Skipping extra row {row_idx}")
            continue

        label = ROW_TO_LABEL[row_idx]

        # Crop row with small padding
        pad_y = 8
        yy1 = max(0, y1 - pad_y)
        yy2 = min(img.shape[0], y2 + pad_y)
        band_img = img_no_lines[yy1:yy2, :]

        digit_images, boxes = extract_digits_from_band(band_img)

        print(f"Row {row_idx} -> label {label}: found {len(digit_images)} digits")

        for digit_img in digit_images:
            saved_count[label] += 1
            filename = f"{label}_{saved_count[label]:03d}.png"
            out_path = os.path.join(OUTPUT_DIR, label, filename)
            cv2.imwrite(out_path, digit_img)

    print("\nSaved counts:")
    for label in sorted(saved_count.keys(), key=int):
        print(f"Class {label}: {saved_count[label]} images")

    print(f"\nDone. Dataset saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()