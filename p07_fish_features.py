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


GLCM_MULTIDIR_OFFSETS = (
    ((0, 1), "0° (d=1, Horizontal)"),
    ((1, 0), "90° (d=1, Vertikal)"),
    ((1, 1), "135° (d=1, Diagonal Utama)"),
    ((1, -1), "45° (d=1, Anti-Diagonal)"),
    ((0, 2), "0° (d=2, Horizontal)"),
    ((2, 0), "90° (d=2, Vertikal)"),
)


def _glcm_stats_detailed(matrix):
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
    var_i = float(max(0.0, np.sum(((levels - mean_i) ** 2) * px)))
    var_j = float(max(0.0, np.sum(((levels - mean_j) ** 2) * py)))
    std_i = float(np.sqrt(var_i))
    std_j = float(np.sqrt(var_j))
    covariance = float(np.sum(matrix * (i - mean_i) * (j - mean_j)))

    if std_i > 0.0 and std_j > 0.0:
        correlation = float(covariance / (std_i * std_j))
    else:
        correlation = 0.0

    return {
        "contrast": contrast,
        "dissimilarity": dissimilarity,
        "homogeneity": homogeneity,
        "correlation": correlation,
        "px": px,
        "py": py,
        "mean_i": mean_i,
        "mean_j": mean_j,
        "var_i": var_i,
        "var_j": var_j,
        "std_i": std_i,
        "std_j": std_j,
        "covariance": covariance,
    }


def _calculate_multidir_glcm_detailed(gray, mask, levels=GLCM_LEVELS):
    # GLCM rata-rata 4 arah (0, 45, 90, 135 derajat) pada jarak 1 dan 2 dengan rincian per offset
    quantized = np.floor(gray.astype(np.float32) * levels / 256.0).astype(np.uint8)
    quantized = np.clip(quantized, 0, levels - 1)

    total_mat = np.zeros((levels, levels), dtype=np.float64)
    h, w = quantized.shape
    per_offset = []

    for (dy, dx), label in GLCM_MULTIDIR_OFFSETS:
        y0_a, y1_a = max(0, -dy), min(h, h - dy)
        x0_a, x1_a = max(0, -dx), min(w, w - dx)
        y0_b, y1_b = y0_a + dy, y1_a + dy
        x0_b, x1_b = x0_a + dx, x1_a + dx

        counts = np.zeros((levels, levels), dtype=np.int64)
        norm = np.zeros((levels, levels), dtype=np.float64)
        if y1_a > y0_a and x1_a > x0_a:
            valid = mask[y0_a:y1_a, x0_a:x1_a] & mask[y0_b:y1_b, x0_b:x1_b]
            if np.any(valid):
                a = quantized[y0_a:y1_a, x0_a:x1_a][valid].astype(np.int32)
                b = quantized[y0_b:y1_b, x0_b:x1_b][valid].astype(np.int32)
                np.add.at(counts, (a, b), 1)
                np.add.at(counts, (b, a), 1)
                s = float(counts.sum())
                if s > 0:
                    norm = counts.astype(np.float64) / s
                    total_mat += norm

        per_offset.append(
            {
                "dy": dy,
                "dx": dx,
                "label": label,
                "counts": counts,
                "total_pairs": int(counts.sum()),
                "norm": norm,
            }
        )

    s_all = float(total_mat.sum())
    avg_mat = total_mat / s_all if s_all > 0 else total_mat.copy()
    stats = _glcm_stats_detailed(avg_mat)
    return {
        "stats": stats,
        "avg_matrix": avg_mat,
        "per_offset": per_offset,
        "quantized": quantized,
    }


def _calculate_multidir_glcm(gray, mask, levels=GLCM_LEVELS):
    # GLCM rata-rata 4 arah (0, 45, 90, 135 derajat) pada jarak 1 dan 2
    res = _calculate_multidir_glcm_detailed(gray, mask, levels=levels)
    s = res["stats"]
    return {
        "contrast": s["contrast"],
        "dissimilarity": s["dissimilarity"],
        "homogeneity": s["homogeneity"],
        "correlation": s["correlation"],
    }


def _calculate_hog_8bins_detailed(canvas_bgr, canvas_mask, sample_count=30):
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
    h_left_raw, bin_edges = np.histogram(ang[:, :64], bins=8, range=(0.0, 180.0), weights=mag[:, :64])
    h_right_raw, _ = np.histogram(ang[:, 64:], bins=8, range=(0.0, 180.0), weights=mag[:, 64:])
    norm_left = float(np.linalg.norm(h_left_raw))
    norm_right = float(np.linalg.norm(h_right_raw))
    h_left = h_left_raw / (norm_left + 1e-6)
    h_right = h_right_raw / (norm_right + 1e-6)
    hog_sum = h_left + h_right
    norm_sum = float(np.linalg.norm(hog_sum))
    hog8 = hog_sum / (norm_sum + 1e-6)

    # Ambil 30 sampel piksel bergradien (mag > 1) merata untuk simulasi manual Sobel -> bin HOG
    ys_g, xs_g = np.where(mag > 1.0)
    sample_gradients = []
    if ys_g.size > 0:
        pick_idx = np.linspace(0, ys_g.size - 1, min(sample_count, ys_g.size), dtype=int)
        for k_i, idx_p in enumerate(pick_idx, start=1):
            y_p, x_p = int(ys_g[idx_p]), int(xs_g[idx_p])
            gx_v, gy_v = float(gx[y_p, x_p]), float(gy[y_p, x_p])
            mag_v = float(mag[y_p, x_p])
            ang_v = float(ang[y_p, x_p])
            bin_v = min(7, int(ang_v // 22.5))
            sample_gradients.append(
                {
                    "id": k_i,
                    "x": x_p,
                    "y": y_p,
                    "gx": gx_v,
                    "gy": gy_v,
                    "mag": mag_v,
                    "ang": ang_v,
                    "bin": bin_v,
                    "zone": "Kiri (Depan)" if x_p < 64 else "Kanan (Belakang)",
                }
            )

    return {
        "hog8": hog8.astype(np.float64),
        "bin_edges": bin_edges.astype(np.float64),
        "h_left_raw": h_left_raw.astype(np.float64),
        "h_right_raw": h_right_raw.astype(np.float64),
        "norm_left": norm_left,
        "norm_right": norm_right,
        "h_left_norm": h_left.astype(np.float64),
        "h_right_norm": h_right.astype(np.float64),
        "hog_sum": hog_sum.astype(np.float64),
        "norm_sum": norm_sum,
        "sample_gradients": sample_gradients,
    }


def _calculate_hog_8bins(canvas_bgr, canvas_mask):
    return _calculate_hog_8bins_detailed(canvas_bgr, canvas_mask)["hog8"]


def extract_16_features_detailed(bgr, mask, sample_count=30):
    # Ekstraksi 16 fitur utama beserta seluruh data perantara untuk pembuktian perhitungan manual Excel
    if mask is None or not np.any(mask):
        raise ValueError("Mask foreground kosong.")

    canvas_bgr, canvas_mask = align_and_crop_fish(bgr, mask, 256, 128)

    hsv = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2HSV)
    hsv_u8 = hsv[canvas_mask]
    hsv_px = hsv_u8.astype(np.float64)
    mean_h = float(np.mean(hsv_px[:, 0]))
    mean_s = float(np.mean(hsv_px[:, 1]))
    mean_v = float(np.mean(hsv_px[:, 2]))
    std_v = float(np.std(hsv_px[:, 2], ddof=0))

    hist_h = np.bincount(hsv_u8[:, 0], minlength=180).astype(np.int64)
    hist_s = np.bincount(hsv_u8[:, 1], minlength=256).astype(np.int64)
    hist_v = np.bincount(hsv_u8[:, 2], minlength=256).astype(np.int64)

    gray_canon = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY)
    glcm_detail = _calculate_multidir_glcm_detailed(gray_canon, canvas_mask, levels=GLCM_LEVELS)
    glcm = glcm_detail["stats"]
    hog_detail = _calculate_hog_8bins_detailed(canvas_bgr, canvas_mask, sample_count=sample_count)
    hog8 = hog_detail["hog8"]

    # Ambil 30 sampel piksel foreground merata pada kanvas 256x128 untuk simulasi RGB -> HSV & Gray 8-level
    ys_fg, xs_fg = np.where(canvas_mask)
    pick_idx = np.linspace(0, ys_fg.size - 1, min(sample_count, ys_fg.size), dtype=int)
    sample_pixels = []
    for k_i, idx_p in enumerate(pick_idx, start=1):
        y_p, x_p = int(ys_fg[idx_p]), int(xs_fg[idx_p])
        b_v, g_v, r_v = [int(c) for c in canvas_bgr[y_p, x_p]]
        h_v, s_v, v_v = [int(c) for c in hsv[y_p, x_p]]
        gr_v = int(gray_canon[y_p, x_p])
        ql_v = int(glcm_detail["quantized"][y_p, x_p])
        sample_pixels.append(
            {
                "id": k_i,
                "x": x_p,
                "y": y_p,
                "r": r_v,
                "g": g_v,
                "b": b_v,
                "h_cv": h_v,
                "s_cv": s_v,
                "v_cv": v_v,
                "gray_cv": gr_v,
                "gray_level_8": ql_v,
            }
        )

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
        "details": {
            "canvas_shape": (int(canvas_bgr.shape[0]), int(canvas_bgr.shape[1])),
            "raw_shape": (int(bgr.shape[0]), int(bgr.shape[1])),
            "raw_foreground_pixels": int(np.sum(mask)),
            "canvas_foreground_pixels": int(canvas_mask.sum()),
            "hist_h": hist_h,
            "hist_s": hist_s,
            "hist_v": hist_v,
            "sample_pixels": sample_pixels,
            "glcm": glcm_detail,
            "hog": hog_detail,
        },
    }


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


def _mask_shape_stats(mask_bool):
    m = mask_bool.astype(np.uint8)
    h, w = m.shape
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0, 1.0, 1.0, (0, 0, w, h)
    cnt = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    bx, by, bw, bh = cv2.boundingRect(cnt)
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    maj, mn = max(rw, rh), max(1.0, min(rw, rh))
    return area / float(h * w), maj / mn, area / float(max(1, bw * bh)), (bx, by, bw, bh)


def _pick_fish_contour_in_tray(fg_u8, tray_box):
    sh, sw = fg_u8.shape[:2]
    tx, ty, tw, th = tray_box
    tcx, tcy = tx + tw * 0.5, ty + th * 0.5
    tray_area = float(max(1, tw * th))

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    cleaned = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, k_open, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close, iterations=2)

    cnts, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_cnt = None
    best_score = -1.0
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        ratio = area / tray_area
        if ratio < 0.03 or ratio > 0.62:
            continue
        M = cv2.moments(cnt)
        if M["m00"] <= 0:
            continue
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        dx = abs(cx - tcx) / max(1.0, tw * 0.5)
        dy = abs(cy - tcy) / max(1.0, th * 0.5)
        if dx > 0.68 or dy > 0.62:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        elong = max(rw, rh) / max(1.0, min(rw, rh))
        elong_bonus = min(2.2, max(0.6, elong / 2.2))
        center_w = max(0.08, (1.0 - 0.55 * dx) * (1.0 - 0.85 * dy)) ** 2
        score = ratio * center_w * elong_bonus
        if score > best_score:
            best_score = score
            best_cnt = cnt

    if best_cnt is None:
        return None, None
    out = np.zeros((sh, sw), dtype=np.uint8)
    cv2.drawContours(out, [best_cnt], -1, 255, thickness=cv2.FILLED)
    bx, by, bw, bh = cv2.boundingRect(best_cnt)
    return out > 0, (int(bx), int(by), int(bw), int(bh))


def segment_fish_smart(bgr, roi=None, alpha_mask=None, is_live=False):
    # Satu pintu segmentasi otomatis: mendukung PNG alpha, ROI manual, kamera live, & deteksi nampan
    h, w = bgr.shape[:2]
    if alpha_mask is not None and np.any(alpha_mask):
        ys, xs = np.where(alpha_mask)
        return alpha_mask, (
            int(xs.min()),
            int(ys.min()),
            int(xs.max() - xs.min() + 1),
            int(ys.max() - ys.min() + 1),
        )

    if roi is not None:
        return segment_fish_grabcut(bgr, roi=roi, iterations=5)

    if is_live:
        return segment_fish_fast_auto(bgr)

    m1, b1 = segment_fish_grabcut(bgr, roi=None, iterations=4)
    if m1 is None:
        return None, None

    area_r, aspect, rect_fill, (bx, by, bw, bh) = _mask_shape_stats(m1)
    is_tray = (area_r > 0.30 and (aspect < 2.25 or rect_fill > 0.63)) or (area_r > 0.46)
    if not is_tray:
        return m1, b1

    # Tahap 2: jika objek awal berupa nampan/alas kotak, pisahkan tubuh ikan di bagian tengah nampan
    scale = min(1.0, 520.0 / float(max(h, w)))
    small = (
        cv2.resize(
            bgr,
            (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1.0
        else bgr.copy()
    )
    sh, sw = small.shape[:2]
    m1_s = cv2.resize(m1.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0

    sx = max(0, int(round(bx * scale)))
    sy = max(0, int(round(by * scale)))
    sbw = min(sw - sx, max(16, int(round(bw * scale))))
    sbh = min(sh - sy, max(16, int(round(bh * scale))))
    sx2, sy2 = sx + sbw, sy + sbh

    blur = cv2.GaussianBlur(small, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)

    if sbw >= sbh:
        wy, wx = max(6, int(sbh * 0.20)), max(3, int(sbw * 0.04))
        floor_box = (sx + wx, sy + wy, sx2 - wx, sy2 - wy)
        b_band = max(5, int(sbh * 0.14))
        bg_sample = np.zeros((sh, sw), dtype=bool)
        bg_sample[sy + wy : sy + wy + b_band, sx + int(sbw * 0.12) : sx2 - int(sbw * 0.12)] = True
        bg_sample[sy2 - wy - b_band : sy2 - wy, sx + int(sbw * 0.12) : sx2 - int(sbw * 0.12)] = True
        core_box = (
            sx + int(sbw * 0.12),
            sy + int(sbh * 0.34),
            sx2 - int(sbw * 0.12),
            sy2 - int(sbh * 0.34),
        )
    else:
        wx, wy = max(6, int(sbw * 0.20)), max(3, int(sbh * 0.04))
        floor_box = (sx + wx, sy + wy, sx2 - wx, sy2 - wy)
        b_band = max(5, int(sbw * 0.14))
        bg_sample = np.zeros((sh, sw), dtype=bool)
        bg_sample[sy + int(sbh * 0.12) : sy2 - int(sbh * 0.12), sx + wx : sx + wx + b_band] = True
        bg_sample[sy + int(sbh * 0.12) : sy2 - int(sbh * 0.12), sx2 - wx - b_band : sx2 - wx] = True
        core_box = (
            sx + int(sbw * 0.34),
            sy + int(sbh * 0.12),
            sx2 - int(sbw * 0.34),
            sy2 - int(sbh * 0.12),
        )

    bg_sample &= m1_s
    fx1, fy1, fx2, fy2 = floor_box
    floor_mask = np.zeros((sh, sw), dtype=bool)
    floor_mask[max(0, fy1) : min(sh, fy2), max(0, fx1) : min(sw, fx2)] = True
    floor_mask &= m1_s
    if int(floor_mask.sum()) < 80:
        return m1, b1

    cx1, cy1, cx2, cy2 = core_box
    core_mask = np.zeros((sh, sw), dtype=bool)
    core_mask[max(0, cy1) : min(sh, cy2), max(0, cx1) : min(sw, cx2)] = True
    core_mask &= floor_mask

    bg_px = lab[bg_sample] if int(bg_sample.sum()) >= 30 else lab[floor_mask]
    bg_med = np.median(bg_px, axis=0)
    bg_mad = np.median(np.abs(bg_px - bg_med), axis=0) + 5.0
    delta = lab - bg_med
    dark_bonus = np.clip((bg_med[0] - lab[:, :, 0]) / 22.0, 0.0, 2.5)
    dist = np.sqrt(
        (delta[:, :, 0] / max(bg_mad[0] * 1.25, 8.0)) ** 2
        + (delta[:, :, 1] / max(bg_mad[1] * 1.05, 5.5)) ** 2
        + (delta[:, :, 2] / max(bg_mad[2] * 1.05, 5.5)) ** 2
    ) + 0.45 * dark_bonus

    d_floor = dist[floor_mask]
    t_pr_fg = float(np.percentile(d_floor, 64))
    t_fg = float(np.percentile(dist[core_mask], 64)) if np.any(core_mask) else float(np.percentile(d_floor, 82))

    gc_mask = np.full((sh, sw), cv2.GC_BGD, dtype=np.uint8)
    gc_mask[floor_mask] = cv2.GC_PR_BGD
    gc_mask[bg_sample & (dist < t_pr_fg)] = cv2.GC_BGD
    gc_mask[floor_mask & (dist >= max(1.25, t_pr_fg))] = cv2.GC_PR_FGD
    gc_mask[core_mask & (dist >= max(1.65, t_fg))] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(small, gc_mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
        fg_u8 = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        m2_s, b2_s = _pick_fish_contour_in_tray(fg_u8, (sx, sy, sbw, sbh))
        if m2_s is not None:
            full_m = cv2.resize(m2_s.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            bx2, by2, bw2, bh2 = b2_s
            return full_m, (
                int(round(bx2 / scale)),
                int(round(by2 / scale)),
                int(round(bw2 / scale)),
                int(round(bh2 / scale)),
            )
    except cv2.error:
        pass
    return m1, b1
