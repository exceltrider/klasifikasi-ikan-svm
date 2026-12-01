# Modul ekstraksi fitur (HSV, GLCM, HOG) dan segmentasi ikan

import math
import cv2
import numpy as np

CLASS_NAMES = ("patin", "gabus", "lele")

# 8 fitur awal (UTS): 4 warna HSV + 4 tekstur GLCM horizontal
FEATURE_NAMES = (
    "mean_h",
    "mean_s",
    "mean_v",
    "std_v",
    "contrast",
    "dissimilarity",
    "homogeneity",
    "correlation",
)

# 16 fitur final: 4 HSV + 4 GLCM 4-arah + 8 HOG
FEATURES_16_NAMES = (
    "mean_h",
    "mean_s",
    "mean_v",
    "std_v",
    "glcm_contrast",
    "glcm_dissimilarity",
    "glcm_homogeneity",
    "glcm_correlation",
    "hog_0",
    "hog_1",
    "hog_2",
    "hog_3",
    "hog_4",
    "hog_5",
    "hog_6",
    "hog_7",
)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
GLCM_LEVELS = 8
MAX_INFERENCE_SIDE = 1200


def resize_longest_side(image, max_side=MAX_INFERENCE_SIDE):
    h, w = image.shape[:2]
    longest = max(w, h)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def load_image_and_mask(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Gambar gagal dibaca: {image_path}")

    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        mask = np.ones(image.shape, dtype=bool)
    elif image.shape[2] == 4:
        bgr = image[:, :, :3]
        mask = image[:, :, 3] > 0
    else:
        bgr = image[:, :, :3]
        mask = np.any(bgr > 8, axis=2)

    if not mask.any():
        raise ValueError("Tidak ada piksel objek (foreground kosong).")
    return bgr, mask


def calculate_glcm_counts_and_norm(gray, mask, levels=GLCM_LEVELS):
    # Kuantisasi grayscale 0-255 ke 8 level (0-7)
    quantized = np.floor(gray.astype(np.float32) * levels / 256.0).astype(np.uint8)
    quantized = np.clip(quantized, 0, levels - 1)

    left = quantized[:, :-1]
    right = quantized[:, 1:]
    valid = mask[:, :-1] & mask[:, 1:]
    a = left[valid].astype(np.int32)
    b = right[valid].astype(np.int32)

    counts = np.zeros((levels, levels), dtype=np.int64)
    if a.size:
        np.add.at(counts, (a, b), 1)
        np.add.at(counts, (b, a), 1)
        matrix = counts.astype(np.float64) / float(counts.sum())
    else:
        matrix = np.zeros((levels, levels), dtype=np.float64)
    return counts, matrix


def calculate_glcm_matrix(gray, mask, levels=GLCM_LEVELS):
    _, matrix = calculate_glcm_counts_and_norm(gray, mask, levels=levels)
    return matrix


def _glcm_stats_from_matrix(matrix):
    i, j = np.indices(matrix.shape)
    diff = np.abs(i - j)

    contrast = float(np.sum(matrix * (diff ** 2)))
    dissimilarity = float(np.sum(matrix * diff))
    homogeneity = float(np.sum(matrix / (1.0 + diff ** 2)))

    px = matrix.sum(axis=1)
    py = matrix.sum(axis=0)
    levels = np.arange(matrix.shape[0], dtype=np.float64)
    mean_i = float(np.sum(levels * px))
    mean_j = float(np.sum(levels * py))
    std_i = float(np.sqrt(max(0.0, np.sum(((levels - mean_i) ** 2) * px))))
    std_j = float(np.sqrt(max(0.0, np.sum(((levels - mean_j) ** 2) * py))))

    if std_i > 0.0 and std_j > 0.0:
        correlation = float(
            np.sum(matrix * (i - mean_i) * (j - mean_j)) / (std_i * std_j)
        )
    else:
        correlation = 0.0

    return {
        "contrast": contrast,
        "dissimilarity": dissimilarity,
        "homogeneity": homogeneity,
        "correlation": correlation,
    }


def calculate_features_from_pixels(hsv_pixels, matrix):
    h = hsv_pixels[:, 0].astype(np.float64)
    s = hsv_pixels[:, 1].astype(np.float64)
    v = hsv_pixels[:, 2].astype(np.float64)
    g = _glcm_stats_from_matrix(matrix)

    return {
        "mean_h": float(np.mean(h)),
        "mean_s": float(np.mean(s)),
        "mean_v": float(np.mean(v)),
        "std_v": float(np.std(v, ddof=0)),
        "contrast": g["contrast"],
        "dissimilarity": g["dissimilarity"],
        "homogeneity": g["homogeneity"],
        "correlation": g["correlation"],
    }


def extract_features_from_bgr_mask(bgr, mask, levels=GLCM_LEVELS):
    # Ekstraksi 8 fitur baseline (HSV + GLCM horizontal)
    if mask is None or not np.any(mask):
        raise ValueError("Mask foreground kosong.")

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hsv_pixels = hsv[mask].reshape(-1, 3)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    glcm_counts, glcm_norm = calculate_glcm_counts_and_norm(gray, mask, levels=levels)
    feats = calculate_features_from_pixels(hsv_pixels, glcm_norm)
    return {
        "features": feats,
        "vector": np.array([feats[name] for name in FEATURE_NAMES], dtype=np.float64),
        "hsv_pixels": hsv_pixels,
        "glcm_counts": glcm_counts,
        "glcm_norm": glcm_norm,
        "pixel_count": int(hsv_pixels.shape[0]),
    }


def align_and_crop_fish(bgr, mask, canvas_w=256, canvas_h=128):
    # Meluruskan orientasi ikan secara horizontal dan menyamakan ukuran kanvas (256x128)
    ys, xs = np.where(mask)
    if ys.size < 25:
        raise ValueError("Area mask terlalu kecil.")

    h, w = bgr.shape[:2]
    pad = 8
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w, int(xs.max()) + pad + 1)
    y2 = min(h, int(ys.max()) + pad + 1)
    crop_bgr = bgr[y1:y2, x1:x2]
    crop_mask = mask[y1:y2, x1:x2].astype(np.uint8) * 255

    # Cari sudut sumbu utama ikan dari kovarians piksel
    cy_pts, cx_pts = np.where(crop_mask > 0)
    cx_mean = float(cx_pts.mean())
    cy_mean = float(cy_pts.mean())
    dx = cx_pts - cx_mean
    dy = cy_pts - cy_mean
    cov_xx = float(np.mean(dx * dx))
    cov_yy = float(np.mean(dy * dy))
    cov_xy = float(np.mean(dx * dy))
    angle_deg = math.degrees(0.5 * math.atan2(2.0 * cov_xy, cov_xx - cov_yy))

    ch, cw = crop_bgr.shape[:2]
    diag = int(math.ceil(math.hypot(cw, ch))) + 8
    M = cv2.getRotationMatrix2D((cx_mean, cy_mean), angle_deg, 1.0)
    M[0, 2] += (diag - cw) * 0.5
    M[1, 2] += (diag - ch) * 0.5

    rot_bgr = cv2.warpAffine(
        crop_bgr, M, (diag, diag), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )
    rot_mask = cv2.warpAffine(
        crop_mask, M, (diag, diag), flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )

    ry, rx = np.where(rot_mask > 0)
    if ry.size < 25:
        rot_bgr, rot_mask = crop_bgr, crop_mask
        ry, rx = np.where(rot_mask > 0)

    tight_bgr = rot_bgr[int(ry.min()) : int(ry.max()) + 1, int(rx.min()) : int(rx.max()) + 1]
    tight_mask = rot_mask[int(ry.min()) : int(ry.max()) + 1, int(rx.min()) : int(rx.max()) + 1]

    if tight_mask.shape[0] > tight_mask.shape[1]:
        tight_bgr = cv2.rotate(tight_bgr, cv2.ROTATE_90_CLOCKWISE)
        tight_mask = cv2.rotate(tight_mask, cv2.ROTATE_90_CLOCKWISE)

    # Sisi tubuh yang lebih tebal diarahkan ke kiri agar konsisten
    mid_x = tight_mask.shape[1] // 2
    if mid_x > 0:
        if int(np.sum(tight_mask[:, mid_x:] > 0)) > int(np.sum(tight_mask[:, :mid_x] > 0)):
            tight_bgr = cv2.flip(tight_bgr, 1)
            tight_mask = cv2.flip(tight_mask, 1)

    th, tw = tight_bgr.shape[:2]
    scale = min((canvas_w - 8) / float(max(1, tw)), (canvas_h - 8) / float(max(1, th)))
    nw = max(4, int(round(tw * scale)))
    nh = max(4, int(round(th * scale)))

    resized_bgr = cv2.resize(tight_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    resized_mask = cv2.resize(tight_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

    canvas_bgr = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    ox = (canvas_w - nw) // 2
    oy = (canvas_h - nh) // 2
    canvas_bgr[oy : oy + nh, ox : ox + nw] = resized_bgr
    canvas_mask[oy : oy + nh, ox : ox + nw] = resized_mask

    return canvas_bgr, (canvas_mask > 0)


def _calculate_multidir_glcm(gray, mask, levels=GLCM_LEVELS):
    # GLCM rata-rata 4 arah (0, 45, 90, 135 derajat) pada jarak 1 dan 2
    quantized = np.floor(gray.astype(np.float32) * levels / 256.0).astype(np.uint8)
    quantized = np.clip(quantized, 0, levels - 1)

    offsets = [(0, 1), (1, 0), (1, 1), (1, -1), (0, 2), (2, 0)]
    total_mat = np.zeros((levels, levels), dtype=np.float64)
    h, w = quantized.shape

    for dy, dx in offsets:
        y0_a, y1_a = max(0, -dy), min(h, h - dy)
        x0_a, x1_a = max(0, -dx), min(w, w - dx)
        y0_b, y1_b = y0_a + dy, y1_a + dy
        x0_b, x1_b = x0_a + dx, x1_a + dx
        if y1_a <= y0_a or x1_a <= x0_a:
            continue

        valid = mask[y0_a:y1_a, x0_a:x1_a] & mask[y0_b:y1_b, x0_b:x1_b]
        if not np.any(valid):
            continue
        a = quantized[y0_a:y1_a, x0_a:x1_a][valid].astype(np.int32)
        b = quantized[y0_b:y1_b, x0_b:x1_b][valid].astype(np.int32)
        mat = np.zeros((levels, levels), dtype=np.float64)
        np.add.at(mat, (a, b), 1.0)
        np.add.at(mat, (b, a), 1.0)
        s = mat.sum()
        if s > 0:
            total_mat += mat / s

    s_all = total_mat.sum()
    if s_all > 0:
        total_mat /= s_all
    return _glcm_stats_from_matrix(total_mat)


def _calculate_hog_8bins(canvas_bgr, canvas_mask):
    # HOG ringkas 8 bin arah gradien (0-180 derajat) dengan CLAHE agar tahan beda cahaya
    gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    norm_gray = np.where(canvas_mask, clahe.apply(gray), 0).astype(np.float32)

    small = cv2.resize(norm_gray, (128, 64), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0

    # Hitung histogram zona depan & belakang lalu gabungkan dan normalisasi L2
    h_left, _ = np.histogram(ang[:, :64], bins=8, range=(0.0, 180.0), weights=mag[:, :64])
    h_right, _ = np.histogram(ang[:, 64:], bins=8, range=(0.0, 180.0), weights=mag[:, 64:])
    h_left = h_left / (float(np.linalg.norm(h_left)) + 1e-6)
    h_right = h_right / (float(np.linalg.norm(h_right)) + 1e-6)
    hog8 = h_left + h_right
    hog8 = hog8 / (float(np.linalg.norm(hog8)) + 1e-6)
    return hog8.astype(np.float64)


def extract_16_features_from_bgr_mask(bgr, mask):
    # Ekstraksi 16 fitur utama: 4 HSV + 4 GLCM 4-arah + 8 HOG
    if mask is None or not np.any(mask):
        raise ValueError("Mask foreground kosong.")

    canvas_bgr, canvas_mask = align_and_crop_fish(bgr, mask, 256, 128)

    hsv = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2HSV)
    hsv_px = hsv[canvas_mask].astype(np.float64)
    mean_h = float(np.mean(hsv_px[:, 0]))
    mean_s = float(np.mean(hsv_px[:, 1]))
    mean_v = float(np.mean(hsv_px[:, 2]))
    std_v = float(np.std(hsv_px[:, 2], ddof=0))

    gray_canon = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY)
    glcm = _calculate_multidir_glcm(gray_canon, canvas_mask, levels=GLCM_LEVELS)
    hog8 = _calculate_hog_8bins(canvas_bgr, canvas_mask)

    feats = {
        "mean_h": mean_h,
        "mean_s": mean_s,
        "mean_v": mean_v,
        "std_v": std_v,
        "glcm_contrast": glcm["contrast"],
        "glcm_dissimilarity": glcm["dissimilarity"],
        "glcm_homogeneity": glcm["homogeneity"],
        "glcm_correlation": glcm["correlation"],
        **{f"hog_{i}": float(hog8[i]) for i in range(8)},
    }
    vec = np.array([feats[name] for name in FEATURES_16_NAMES], dtype=np.float64)
    return {
        "features": feats,
        "vector": vec,
        "pixel_count": int(canvas_mask.sum()),
    }


def _clean_mask_and_bbox(binary_u8, min_area_ratio=0.015, max_area_ratio=0.92):
    h, w = binary_u8.shape[:2]
    total_area = float(h * w)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(binary_u8, cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    cx_img, cy_img = w * 0.5, h * 0.5
    best_contour = None
    best_score = -1.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        ratio = area / total_area
        if ratio < min_area_ratio or ratio > max_area_ratio:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        cx, cy = x + bw * 0.5, y + bh * 0.5
        dist = np.hypot((cx - cx_img) / max(w, 1), (cy - cy_img) / max(h, 1))
        center_bonus = max(0.2, 1.2 - dist)
        touches = int(x <= 2) + int(y <= 2) + int(x + bw >= w - 2) + int(y + bh >= h - 2)
        border_penalty = 0.25 if touches >= 3 else 1.0
        score = ratio * center_bonus * border_penalty
        if score > best_score:
            best_score = score
            best_contour = cnt

    if best_contour is None:
        return None, None

    out_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(out_mask, [best_contour], -1, 255, thickness=cv2.FILLED)
    x, y, bw, bh = cv2.boundingRect(best_contour)
    return out_mask > 0, (int(x), int(y), int(bw), int(bh))


def segment_fish_background_diff(bgr, bg_bgr, threshold=28):
    # Segmentasi dengan selisih frame saat ini terhadap frame latar kosong
    if bg_bgr is None or bg_bgr.shape != bgr.shape:
        return None, None
    diff = cv2.absdiff(cv2.GaussianBlur(bgr, (7, 7), 0), cv2.GaussianBlur(bg_bgr, (7, 7), 0))
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(diff_gray, threshold, 255, cv2.THRESH_BINARY)
    return _clean_mask_and_bbox(thresh, min_area_ratio=0.015, max_area_ratio=0.88)


def segment_fish_fast_auto(bgr, roi=None):
    # Segmentasi otomatis cepat untuk kamera live berbasis jarak warna Lab terhadap tepi frame
    h, w = bgr.shape[:2]
    if roi is not None:
        rx, ry, rw, rh = roi
        rx, ry = max(0, min(rx, w - 2)), max(0, min(ry, h - 2))
        rw, rh = max(2, min(rw, w - rx)), max(2, min(rh, h - ry))
        sub = bgr[ry : ry + rh, rx : rx + rw]
    else:
        rx, ry, rw, rh = 0, 0, w, h
        sub = bgr

    sh, sw = sub.shape[:2]
    scale = min(1.0, 420.0 / float(max(sh, sw)))
    if scale < 1.0:
        small = cv2.resize(
            sub, (max(16, int(round(sw * scale))), max(16, int(round(sh * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = sub

    sm_h, sm_w = small.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)

    band = max(4, min(sm_h, sm_w) // 14)
    border = np.concatenate(
        [
            lab[:band, :, :].reshape(-1, 3),
            lab[-band:, :, :].reshape(-1, 3),
            lab[:, :band, :].reshape(-1, 3),
            lab[:, -band:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border, axis=0)
    bg_mad = np.median(np.abs(border - bg_med), axis=0) + 6.0

    delta = lab - bg_med
    dist = np.sqrt(
        (delta[:, :, 0] / max(bg_mad[0] * 1.35, 10.0)) ** 2
        + (delta[:, :, 1] / max(bg_mad[1] * 1.15, 7.0)) ** 2
        + (delta[:, :, 2] / max(bg_mad[2] * 1.15, 7.0)) ** 2
    )

    dist_u8 = np.clip(dist * 32.0, 0, 255).astype(np.uint8)
    otsu_t, thresh = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu_t < 24 or float(np.percentile(dist, 92)) < 1.35:
        return None, None

    mask_small, bbox_small = _clean_mask_and_bbox(thresh, min_area_ratio=0.02, max_area_ratio=0.88)
    if mask_small is None:
        return None, None

    mask_sub = cv2.resize(mask_small.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST).astype(bool)
    full_mask = np.zeros((h, w), dtype=bool)
    full_mask[ry : ry + rh, rx : rx + rw] = mask_sub

    bx, by, bw, bh = bbox_small
    full_bbox = (
        int(round(rx + bx / scale)),
        int(round(ry + by / scale)),
        int(round(bw / scale)),
        int(round(bh / scale)),
    )
    return full_mask, full_bbox


def segment_fish_grabcut(bgr, roi=None, iterations=4):
    # Segmentasi GrabCut untuk foto statis atau hasil tangkapan kamera
    h, w = bgr.shape[:2]
    scale = min(1.0, 520.0 / float(max(h, w)))
    if scale < 1.0:
        small = cv2.resize(
            bgr, (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = bgr.copy()

    sh, sw = small.shape[:2]
    if roi is not None:
        rx, ry, rw, rh = roi
        x1 = max(1, min(sw - 5, int(round(rx * scale))))
        y1 = max(1, min(sh - 5, int(round(ry * scale))))
        bw = max(4, min(sw - x1 - 1, int(round(rw * scale))))
        bh = max(4, min(sh - y1 - 1, int(round(rh * scale))))
        rect = (x1, y1, bw, bh)
    else:
        _, auto_box = segment_fish_fast_auto(small)
        box_ratio = (auto_box[2] * auto_box[3]) / float(max(1, sh * sw)) if auto_box is not None else 1.0
        if auto_box is not None and 0.04 <= box_ratio <= 0.78:
            ax, ay, aw, ah = auto_box
            px, py = max(6, int(aw * 0.08)), max(6, int(ah * 0.08))
            x1, y1 = max(2, ax - px), max(2, ay - py)
            x2, y2 = min(sw - 2, ax + aw + px), min(sh - 2, ay + ah + py)
            rect = (x1, y1, max(10, x2 - x1), max(10, y2 - y1))
        else:
            mx, my = max(4, int(sw * 0.08)), max(4, int(sh * 0.08))
            rect = (mx, my, sw - 2 * mx, sh - 2 * my)

    gc_mask = np.zeros((sh, sw), dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    try:
        cv2.grabCut(small, gc_mask, rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return segment_fish_fast_auto(bgr, roi=roi)

    fg_u8 = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    mask_small, bbox_small = _clean_mask_and_bbox(fg_u8, min_area_ratio=0.015, max_area_ratio=0.92)
    if mask_small is None:
        return segment_fish_fast_auto(bgr, roi=roi)

    full_mask = cv2.resize(mask_small.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    bx, by, bw, bh = bbox_small
    full_bbox = (
        int(round(bx / scale)),
        int(round(by / scale)),
        int(round(bw / scale)),
        int(round(bh / scale)),
    )
    return full_mask, full_bbox
