import argparse
import os
import cv2
import numpy as np
import tensorflow as tf

IMG_SIZE = 64
DEFAULT_MODEL_PATH = "best_nepali_digit_model.keras"
DEFAULT_DATASET_DIR = "dataset"
NEPALI_DIGITS = ["०", "१", "२", "३", "४", "५", "६", "७", "८", "९"]


def resize_with_padding(img, size=64):
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((size, size), dtype=np.uint8)

    scale = min((size - 8) / w, (size - 8) / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((size, size), dtype=np.uint8)
    x = (size - new_w) // 2
    y = (size - new_h) // 2
    canvas[y : y + new_h, x : x + new_w] = resized
    return canvas


def remove_horizontal_lines(gray_img, kernel_divisor=15, min_kernel=25):
    """Match extract-digits.py: return grayscale with ruling lines reduced."""
    _, th_inv = cv2.threshold(
        gray_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    k = max(min_kernel, gray_img.shape[1] // kernel_divisor)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1))
    lines = cv2.morphologyEx(th_inv, cv2.MORPH_OPEN, h_kernel)
    cleaned_inv = cv2.subtract(th_inv, lines)
    return 255 - cleaned_inv


def extract_digit_patch_like_dataset(gray_cell):
    """
    Match extract-digits.py `extract_digit_from_cell`: line clean → Otsu →
    largest component → resize_with_padding. Your `dataset/*.png` files are
    built this way; the model learns from that appearance, not from raw CC
    crops of inverted binary.
    """
    cell_clean = remove_horizontal_lines(gray_cell, kernel_divisor=5, min_kernel=12)
    _, th = cv2.threshold(
        cell_clean, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
    if num_labels <= 1:
        return resize_with_padding(th, IMG_SIZE)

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
        ys, xs = np.where(th > 0)
        if len(xs) == 0 or len(ys) == 0:
            return resize_with_padding(th, IMG_SIZE)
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
    return resize_with_padding(digit, IMG_SIZE)


def patch_to_model_input(patch64):
    """Same normalization as train.py on 64×64 grayscale."""
    x = patch64.astype("float32") / 255.0
    x = np.expand_dims(x, axis=-1)
    x = np.expand_dims(x, axis=0)
    return x


def preprocess_debug_box_crop(gray_crop):
    """
    Exactly what train.py does: take the pixels inside the debug rectangle and
    resize to 64×64 (no extra thresholding — matches green box content).
    """
    if gray_crop is None or gray_crop.size == 0:
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    return cv2.resize(gray_crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def load_training_gallery(dataset_dir=DEFAULT_DATASET_DIR):
    """
    Load all 64×64 training crops (same as train.py) for nearest-neighbor decode.
    With ~30 samples, softmax often mislabels; NN in pixel space is a strong fix.
    """
    gallery = []
    if not os.path.isdir(dataset_dir):
        return gallery
    for label in range(10):
        folder = os.path.join(dataset_dir, str(label))
        if not os.path.isdir(folder):
            continue
        for fn in os.listdir(folder):
            if not fn.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                continue
            path = os.path.join(folder, fn)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            gallery.append((img.astype(np.float32) / 255.0, label))
    return gallery


def predict_nearest_neighbor(patch64_uint8, gallery):
    """Return (class, mse_to_best, runner_up_margin)."""
    if not gallery:
        return 0, float("inf"), 0.0
    q = patch64_uint8.astype(np.float32) / 255.0
    qf = q.reshape(-1)
    dists = []
    for ref, label in gallery:
        rf = ref.reshape(-1)
        mse = float(np.mean((qf - rf) ** 2))
        dists.append((mse, label))
    dists.sort(key=lambda t: t[0])
    best_mse, best_label = dists[0]
    second_mse = dists[1][0] if len(dists) > 1 else best_mse
    margin = second_mse - best_mse
    return best_label, best_mse, margin


def _embedding_submodel(full_model):
    """128-D relu features before dropout + softmax."""
    # Sequential: ... Dense(128) -> Dropout -> Dense(softmax)
    # Use layers[0].input so loaded models expose a graph input reliably.
    return tf.keras.Model(
        inputs=full_model.layers[0].input,
        outputs=full_model.layers[-3].output,
    )


def build_embedding_bank(full_model, gallery):
    """Precompute L2-normalized embeddings for all training crops."""
    if not gallery:
        return None, None
    emb_m = _embedding_submodel(full_model)
    refs = np.stack([g[0] for g in gallery], axis=0)
    refs = np.expand_dims(refs, axis=-1)
    embs = emb_m.predict(refs, batch_size=32, verbose=0)
    embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)
    labels = np.array([g[1] for g in gallery], dtype=np.int32)
    return embs, labels


def predict_nearest_embedding(patch64_uint8, full_model, emb_bank, emb_labels):
    """Cosine nearest neighbor in CNN feature space."""
    if emb_bank is None:
        return 0, -1.0, 0.0
    emb_m = _embedding_submodel(full_model)
    x = patch_to_model_input(patch64_uint8)
    q = emb_m.predict(x, verbose=0)[0]
    q = q / (np.linalg.norm(q) + 1e-8)
    sims = emb_bank @ q
    order = np.argsort(-sims)
    best_i = int(order[0])
    best_label = int(emb_labels[best_i])
    best_sim = float(sims[best_i])
    second_sim = float(sims[order[1]]) if len(order) > 1 else best_sim
    return best_label, best_sim, second_sim


def binary_ink_for_detection(gray_img):
    """White ink on black for connected-components / box finding."""
    gray_clean = remove_horizontal_lines(gray_img)
    _, th_inv = cv2.threshold(
        gray_clean, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    return th_inv


def merge_boxes(boxes, gap=8):
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[0])
    merged = [list(boxes[0])]
    for x, y, w, h in boxes[1:]:
        last = merged[-1]
        last_x, last_y, last_w, last_h = last
        last_x2 = last_x + last_w
        x2 = x + w
        overlap_or_close = x <= last_x2 + gap
        vertical_overlap = not (y > last_y + last_h or last_y > y + h)
        if overlap_or_close and vertical_overlap:
            nx1 = min(last_x, x)
            ny1 = min(last_y, y)
            nx2 = max(last_x2, x2)
            ny2 = max(last_y + last_h, y + h)
            merged[-1] = [nx1, ny1, nx2 - nx1, ny2 - ny1]
        else:
            merged.append([x, y, w, h])
    return [tuple(b) for b in merged]


def extract_digit_rois_largest_blobs(gray_img, k=3):
    """
    Take the k largest ink blobs (by area), left-to-right. Works when vertical
    gap splitting misaligns but digits separate as distinct connected components.
    """
    H, W = gray_img.shape
    ink = binary_ink_for_detection(gray_img)
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    min_area = max(80, (H * W) // 800)
    candidates = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        if h < max(10, int(H * 0.1)):
            continue
        if w < max(4, int(W * 0.015)):
            continue
        if h > H * 0.98 and w > W * 0.98:
            continue
        candidates.append((area, x, y, w, h))
    if not candidates:
        return []
    candidates.sort(key=lambda t: t[0], reverse=True)
    top = candidates[:k]
    top.sort(key=lambda t: t[1])
    rois = []
    for _area, x, y, w, h in top:
        pad = 4
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(W, x + w + pad)
        y2 = min(H, y + h + pad)
        gray_crop = gray_img[y1:y2, x1:x2]
        rois.append((gray_crop, (x1, y1, x2, y2)))
    return rois


def extract_digit_rois_components(gray_img, expected_digits=None):
    cleaned_inv = binary_ink_for_detection(gray_img)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(cleaned_inv, 8)
    H, W = cleaned_inv.shape
    min_area = max(30, (H * W) // 4000)
    min_h = max(8, int(H * 0.12))
    min_w = max(4, int(W * 0.015))

    boxes = []
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        if h < min_h or w < min_w:
            continue
        if h > H * 0.98 and w > W * 0.98:
            continue
        boxes.append((x, y, w, h))

    boxes = merge_boxes(boxes, gap=max(6, W // 100))
    boxes.sort(key=lambda b: b[0])

    if expected_digits is not None and len(boxes) > expected_digits:
        scored = []
        for b in boxes:
            x, y, w, h = b
            score = w * h * h
            scored.append((score, b))
        top = [
            b
            for _, b in sorted(scored, key=lambda t: t[0], reverse=True)[
                :expected_digits
            ]
        ]
        boxes = sorted(top, key=lambda b: b[0])

    # Return grayscale crops from original (not binary) for extract_digit_patch_like_dataset
    rois = []
    for x, y, w, h in boxes:
        pad = 4
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(W, x + w + pad)
        y2 = min(H, y + h + pad)
        gray_crop = gray_img[y1:y2, x1:x2]
        rois.append((gray_crop, (x1, y1, x2, y2)))

    return rois


def _ink_x_range(binary_inv):
    proj = np.sum(binary_inv > 0, axis=0)
    xs = np.where(proj > 0)[0]
    if len(xs) == 0:
        return 0, binary_inv.shape[1]
    return int(xs[0]), int(xs[-1]) + 1


def _vertical_split_boundaries(binary_roi, n_columns):
    """
    Place n_columns-1 cuts at columns where vertical ink projection is lowest
    (gaps between digits). Falls back to equal widths if ink is flat.
    """
    H, W = binary_roi.shape
    if n_columns <= 1:
        return [0, W]

    proj = np.sum(binary_roi > 0, axis=0).astype(np.float64)
    k = max(5, W // 35)
    kernel = np.ones(k, dtype=np.float64) / k
    smooth = np.convolve(proj, kernel, mode="same")

    if n_columns == 2:
        lo, hi = W // 5, 4 * W // 5
        best_s, best_v = None, np.inf
        for s in range(lo, hi):
            v = smooth[s]
            if v < best_v:
                best_v, best_s = v, s
        return [0, best_s, W]

    if n_columns == 3:
        min_gap = max(3, W // 25)
        lo1, hi1 = W // 8, W // 2 - min_gap
        lo2, hi2 = W // 2 + min_gap, 7 * W // 8
        lo1 = max(1, lo1)
        hi1 = min(W - 1, hi1)
        lo2 = max(1, lo2)
        hi2 = min(W - 1, hi2)
        best_score = np.inf
        best = (W // 3, 2 * W // 3)
        for s1 in range(lo1, hi1):
            for s2 in range(lo2, hi2):
                if s2 <= s1 + min_gap:
                    continue
                score = float(smooth[s1] + smooth[s2])
                if score < best_score:
                    best_score = score
                    best = (s1, s2)
        return [0, best[0], best[1], W]

    # Generic fallback: equal column boundaries
    return [int(round(i * W / n_columns)) for i in range(n_columns + 1)]


def extract_digit_rois_grid_equal(gray_img, n_columns):
    """Equal-width columns on full width."""
    H, W = gray_img.shape
    col_w = W // n_columns
    rois = []
    for i in range(n_columns):
        x1 = i * col_w
        x2 = W if i == n_columns - 1 else (i + 1) * col_w
        cell = gray_img[:, x1:x2]
        rois.append((cell, (x1, 0, x2, H)))
    return rois


def extract_digit_rois_grid_gaps(gray_img, n_columns):
    """
    Crop to ink horizontally, then split at vertical-projection minima so each
    digit sits in its own column (fixes 748 vs 888 when equal thirds mis-cut).
    """
    H, W = gray_img.shape
    ink = binary_ink_for_detection(gray_img)
    x0, x1 = _ink_x_range(ink)
    ink_roi = ink[:, x0:x1]
    if ink_roi.size == 0:
        return extract_digit_rois_grid_equal(gray_img, n_columns)

    boundaries_rel = _vertical_split_boundaries(ink_roi, n_columns)
    rois = []
    for i in range(len(boundaries_rel) - 1):
        a = boundaries_rel[i]
        b = boundaries_rel[i + 1]
        xa = x0 + a
        xb = x0 + b
        pad = 2
        xa = max(0, xa - pad)
        xb = min(W, xb + pad)
        cell = gray_img[:, xa:xb]
        rois.append((cell, (xa, 0, xb, H)))
    return rois


def draw_debug(image_path, boxes, out_path="debug_boxes.png"):
    img = cv2.imread(image_path)
    if img is None:
        return
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.imwrite(out_path, img)


def predict_multi_image(
    gray_orig: np.ndarray,
    model,
    *,
    layout: str = "blobs",
    expected_digits: int = 3,
    decode: str = "embedding",
    preprocess: str = "box",
    box_source: str = "original",
    dataset_dir: str = DEFAULT_DATASET_DIR,
    gallery=None,
    emb_bank=None,
    emb_labels=None,
):
    """
    Run multi-digit prediction on a grayscale image (HxW uint8).
    Pass pre-loaded model; optionally pass pre-built gallery / embedding bank
    (from load_training_gallery + build_embedding_bank) to avoid reloading.
    Returns a JSON-friendly dict.
    """
    gray = remove_horizontal_lines(gray_orig.copy(), kernel_divisor=15, min_kernel=25)

    use_gallery = decode in ("nearest", "embedding", "both")
    if use_gallery and not gallery:
        gallery = load_training_gallery(dataset_dir)
    if not gallery and decode in ("nearest", "embedding"):
        decode = "softmax"

    if emb_bank is None and gallery and decode in ("embedding", "both"):
        emb_bank, emb_labels = build_embedding_bank(model, gallery)
    elif decode not in ("embedding", "both"):
        emb_bank, emb_labels = None, None

    if layout == "grid":
        n = expected_digits if expected_digits > 0 else 3
        rois = extract_digit_rois_grid_gaps(gray, n_columns=n)
    elif layout == "grid-equal":
        n = expected_digits if expected_digits > 0 else 3
        rois = extract_digit_rois_grid_equal(gray, n_columns=n)
    elif layout == "blobs":
        k = expected_digits if expected_digits > 0 else 3
        rois = extract_digit_rois_largest_blobs(gray, k=k)
    else:
        exp = expected_digits if expected_digits > 0 else None
        rois = extract_digit_rois_components(gray, expected_digits=exp)

    if not rois:
        return {
            "ok": True,
            "digits": [],
            "nepali": [],
            "number_string": "",
            "boxes": [],
            "decode": decode,
            "detail": {},
        }

    digits_sf = []
    digits_px = []
    digits_emb = []
    nepali_px = []
    nepali_emb = []
    confidences_sf = []
    mse_nn = []
    sim_emb = []
    boxes_out = []

    for idx, (gray_crop, box) in enumerate(rois):
        if preprocess == "box":
            x1, y1, x2, y2 = [int(v) for v in box]
            src = gray_orig if box_source == "original" else gray
            h, w = src.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            crop = src[y1:y2, x1:x2]
            patch64 = preprocess_debug_box_crop(crop)
        else:
            patch64 = extract_digit_patch_like_dataset(gray_crop)

        x = patch_to_model_input(patch64)
        pred = model.predict(x, verbose=0)[0]
        cls_sf = int(np.argmax(pred))
        conf_sf = float(np.max(pred))
        digits_sf.append(cls_sf)
        confidences_sf.append(round(conf_sf * 100, 2))

        if gallery:
            cls_px, mse, _margin = predict_nearest_neighbor(patch64, gallery)
            digits_px.append(cls_px)
            nepali_px.append(NEPALI_DIGITS[cls_px])
            mse_nn.append(round(mse, 5))
        if emb_bank is not None:
            cls_e, best_sim, _s2 = predict_nearest_embedding(
                patch64, model, emb_bank, emb_labels
            )
            digits_emb.append(cls_e)
            nepali_emb.append(NEPALI_DIGITS[cls_e])
            sim_emb.append(round(best_sim, 4))
        boxes_out.append([int(box[0]), int(box[1]), int(box[2]), int(box[3])])

    detail = {
        "softmax": {"digits": digits_sf, "confidence_pct": confidences_sf},
        "pixel_nn": {"digits": digits_px, "nepali": nepali_px, "mse": mse_nn},
        "embedding": {"digits": digits_emb, "nepali": nepali_emb, "cosine": sim_emb},
    }

    if decode == "softmax":
        primary_digits, primary_nepali = digits_sf, [NEPALI_DIGITS[i] for i in digits_sf]
    elif decode == "nearest":
        primary_digits, primary_nepali = digits_px, nepali_px
    elif decode == "embedding":
        primary_digits, primary_nepali = digits_emb, nepali_emb
    else:
        primary_digits, primary_nepali = digits_emb, nepali_emb

    num_str = "".join(str(d) for d in primary_digits)

    return {
        "ok": True,
        "digits": primary_digits,
        "nepali": primary_nepali,
        "number_string": num_str,
        "boxes": boxes_out,
        "decode": decode,
        "layout": layout,
        "preprocess": preprocess,
        "box_source": box_source,
        "detail": detail,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Predict multiple Nepali digits from one image."
    )
    parser.add_argument("--image", default="image.png", help="Path to input image")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to model")
    parser.add_argument(
        "--expected-digits",
        type=int,
        default=3,
        help="With layout=grid: number of columns. With layout=components: max boxes kept.",
    )
    parser.add_argument(
        "--layout",
        choices=("grid", "grid-equal", "blobs", "components"),
        default="blobs",
        help="blobs = k largest ink components L→R (often best for 748); "
        "grid = ink crop + vertical gap cuts; grid-equal = equal columns; "
        "components = merged CC boxes.",
    )
    parser.add_argument(
        "--debug-boxes",
        action="store_true",
        help="Save a debug image with detected boxes",
    )
    parser.add_argument(
        "--save-patches",
        action="store_true",
        help="Save per-digit 64x64 patches to debug_patches/ for inspection.",
    )
    parser.add_argument(
        "--decode",
        choices=("softmax", "nearest", "embedding", "both"),
        default="embedding",
        help="embedding = nearest neighbor in CNN 128-D features (recommended); "
        "nearest = raw pixel MSE vs dataset/; softmax = classifier only; "
        "both = softmax + embedding.",
    )
    parser.add_argument(
        "--dataset-dir",
        default=DEFAULT_DATASET_DIR,
        help="Folder with class 0..9 images (used when --decode nearest or both).",
    )
    parser.add_argument(
        "--preprocess",
        choices=("box", "extract"),
        default="box",
        help="box = crop debug rectangle → resize 64×64 like train.py (default); "
        "extract = same pipeline as extract-digits.py (threshold + pad).",
    )
    parser.add_argument(
        "--box-source",
        choices=("original", "processed"),
        default="original",
        help="original = pixels inside the box on the raw image (matches debug_boxes.png); "
        "processed = crop after line-removal (what detection used).",
    )
    args = parser.parse_args()

    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    gray_orig = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if gray_orig is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    # Detection uses line-cleaned gray; model can use original box crops (default).
    model = tf.keras.models.load_model(args.model)

    gallery = []
    if args.decode in ("nearest", "embedding", "both"):
        gallery = load_training_gallery(args.dataset_dir)
        if not gallery and args.decode in ("nearest", "embedding"):
            print(
                f"Warning: no training images in {args.dataset_dir}; "
                "falling back to softmax decode."
            )
            args.decode = "softmax"

    emb_bank = None
    emb_labels = None
    if gallery and args.decode in ("embedding", "both"):
        emb_bank, emb_labels = build_embedding_bank(model, gallery)

    result = predict_multi_image(
        gray_orig,
        model,
        layout=args.layout,
        expected_digits=args.expected_digits,
        decode=args.decode,
        preprocess=args.preprocess,
        box_source=args.box_source,
        dataset_dir=args.dataset_dir,
        gallery=gallery,
        emb_bank=emb_bank,
        emb_labels=emb_labels,
    )

    if not result.get("boxes"):
        print("No digits detected.")
        print("Predicted digits array: []")
        return

    if args.save_patches:
        os.makedirs("debug_patches", exist_ok=True)
        if args.preprocess == "box":
            gray = remove_horizontal_lines(
                gray_orig.copy(), kernel_divisor=15, min_kernel=25
            )
            for idx, box in enumerate(result["boxes"]):
                x1, y1, x2, y2 = box
                src = gray_orig if args.box_source == "original" else gray
                h, w = src.shape[:2]
                xa, ya = max(0, x1), max(0, y1)
                xb, yb = min(w, x2), min(h, y2)
                crop = src[ya:yb, xa:xb]
                patch64 = preprocess_debug_box_crop(crop)
                cv2.imwrite(
                    os.path.join("debug_patches", f"patch_{idx:02d}.png"), patch64
                )
        else:
            print("save-patches: skipped (only implemented for preprocess=box)")

    boxes = [tuple(b) for b in result["boxes"]]
    if args.debug_boxes:
        draw_debug(args.image, boxes)

    d = result["detail"]
    digits_sf = d["softmax"]["digits"]
    confidences_sf = d["softmax"]["confidence_pct"]
    digits_px = d["pixel_nn"]["digits"]
    nepali_px = d["pixel_nn"]["nepali"]
    mse_nn = d["pixel_nn"]["mse"]
    digits_emb = d["embedding"]["digits"]
    nepali_emb = d["embedding"]["nepali"]
    sim_emb = d["embedding"]["cosine"]

    print("Layout:", args.layout)
    print("Decode:", args.decode)
    print("Preprocess:", args.preprocess, "| box_source:", args.box_source)

    if args.decode == "softmax":
        print("Predicted digits array:", digits_sf)
        print("Predicted Nepali digits:", [NEPALI_DIGITS[i] for i in digits_sf])
        print("Predicted number string:", "".join(str(d) for d in digits_sf))
        print("Softmax confidence per digit (%):", confidences_sf)
    elif args.decode == "nearest":
        print("Predicted digits array:", digits_px)
        print("Predicted Nepali digits:", nepali_px)
        print("Predicted number string:", "".join(str(d) for d in digits_px))
        print("Pixel NN MSE (lower = closer):", mse_nn)
    elif args.decode == "embedding":
        print("Predicted digits array:", digits_emb)
        print("Predicted Nepali digits:", nepali_emb)
        print("Predicted number string:", "".join(str(d) for d in digits_emb))
        print("Embedding cosine similarity (higher = closer):", sim_emb)
    else:
        print("Softmax digits:", digits_sf, "conf %:", confidences_sf)
        print("Pixel NN:", digits_px, "MSE:", mse_nn)
        print("Embedding NN:", digits_emb, "Nepali:", nepali_emb, "cos:", sim_emb)
        print("Primary string (embedding):", "".join(str(d) for d in digits_emb))
    if args.debug_boxes:
        print("Saved debug boxes image: debug_boxes.png")
    if args.save_patches:
        print("Saved patches under: debug_patches/")


if __name__ == "__main__":
    main()
