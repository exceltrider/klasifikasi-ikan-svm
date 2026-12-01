from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# -------------------- SETTINGS --------------------
PROJECT_DIR = Path(r"D:\Project\Klasifikasi Ikan SVM")
INPUT_DIR = PROJECT_DIR / "dataset_sam_compressed"
OUTPUT_DIR = PROJECT_DIR / "hasil"
EXCEL_PATH = OUTPUT_DIR / "baseline_hsv_glcm.xlsx"
CSV_PATH = OUTPUT_DIR / "baseline_hsv_glcm.csv"

CLASS_NAMES = ("patin", "gabus", "lele")
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
GLCM_LEVELS = 8
# --------------------------------------------------


def load_image_and_mask(image_path):
    """Load the fish image and use alpha transparency to exclude background pixels."""
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("Image could not be read.")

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
        raise ValueError("No foreground pixels found.")

    return bgr, mask


def glcm_features(gray, mask, levels=GLCM_LEVELS):
    """Calculate horizontal symmetric GLCM features using 8 gray levels."""
    quantized = np.floor(gray.astype(np.float32) * levels / 256).astype(np.uint8)
    quantized = np.clip(quantized, 0, levels - 1)

    left = quantized[:, :-1]
    right = quantized[:, 1:]
    valid = mask[:, :-1] & mask[:, 1:]

    a = left[valid].astype(np.int32)
    b = right[valid].astype(np.int32)

    if a.size == 0:
        return {
            "glcm_contrast": 0.0,
            "glcm_dissimilarity": 0.0,
            "glcm_homogeneity": 0.0,
            "glcm_energy": 0.0,
            "glcm_correlation": 0.0,
            "glcm_asm": 0.0,
        }

    matrix = np.zeros((levels, levels), dtype=np.float64)
    np.add.at(matrix, (a, b), 1)
    np.add.at(matrix, (b, a), 1)
    matrix /= matrix.sum()

    i, j = np.indices(matrix.shape)
    difference = np.abs(i - j)
    contrast = float(np.sum(matrix * (difference ** 2)))
    dissimilarity = float(np.sum(matrix * difference))
    homogeneity = float(np.sum(matrix / (1.0 + difference ** 2)))
    asm = float(np.sum(matrix ** 2))
    energy = float(np.sqrt(asm))

    px = matrix.sum(axis=1)
    py = matrix.sum(axis=0)
    values = np.arange(levels, dtype=np.float64)
    mean_x = float(np.sum(values * px))
    mean_y = float(np.sum(values * py))
    std_x = float(np.sqrt(np.sum(((values - mean_x) ** 2) * px)))
    std_y = float(np.sqrt(np.sum(((values - mean_y) ** 2) * py)))

    if std_x > 0 and std_y > 0:
        correlation = float(
            np.sum(matrix * (i - mean_x) * (j - mean_y)) / (std_x * std_y)
        )
    else:
        correlation = 0.0

    return {
        "glcm_contrast": contrast,
        "glcm_dissimilarity": dissimilarity,
        "glcm_homogeneity": homogeneity,
        "glcm_energy": energy,
        "glcm_correlation": correlation,
        "glcm_asm": asm,
    }


def extract_features(image_path, class_name):
    bgr, mask = load_image_and_mask(image_path)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    h = hsv[:, :, 0][mask].astype(np.float32)
    s = hsv[:, :, 1][mask].astype(np.float32)
    v = hsv[:, :, 2][mask].astype(np.float32)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    row = {
        "filename": image_path.name,
        "class": class_name,
        "mean_h": float(np.mean(h)),
        "std_h": float(np.std(h)),
        "mean_s": float(np.mean(s)),
        "std_s": float(np.std(s)),
        "mean_v": float(np.mean(v)),
        "std_v": float(np.std(v)),
    }
    row.update(glcm_features(gray, mask))
    return row


def main():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Input folder not found: {INPUT_DIR}\n"
            "Check that the compressed dataset exists."
        )

    rows = []
    errors = []

    for class_name in CLASS_NAMES:
        class_folder = INPUT_DIR / class_name
        if not class_folder.exists():
            print(f"[WARNING] Missing folder: {class_folder}")
            continue

        image_paths = sorted(
            path for path in class_folder.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        for image_path in image_paths:
            try:
                rows.append(extract_features(image_path, class_name))
            except Exception as error:
                errors.append({
                    "filename": str(image_path.relative_to(INPUT_DIR)),
                    "error": str(error),
                })
            print(
                f"\rImages processed successfully: {len(rows)}",
                end="",
                flush=True,
            )

    print()
    if not rows:
        raise RuntimeError(
            "No features extracted. Check the dataset_sam_compressed folders."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    features = (
        pd.DataFrame(rows)
        .sort_values(["class", "filename"])
        .reset_index(drop=True)
    )
    counts = (
        features.groupby("class")
        .size()
        .reindex(CLASS_NAMES, fill_value=0)
        .rename("image_count")
        .reset_index()
    )

    features.to_csv(CSV_PATH, index=False)
    with pd.ExcelWriter(EXCEL_PATH, engine="openpyxl") as writer:
        features.to_excel(writer, sheet_name="Data Fitur", index=False)
        counts.to_excel(writer, sheet_name="Jumlah Data", index=False)

        if errors:
            pd.DataFrame(errors).to_excel(
                writer, sheet_name="File Bermasalah", index=False
            )

        for worksheet in writer.sheets.values():
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
            for cells in worksheet.columns:
                max_length = max(
                    len(str(cell.value)) if cell.value is not None else 0
                    for cell in cells
                )
                worksheet.column_dimensions[
                    cells[0].column_letter
                ].width = min(max(max_length + 2, 12), 30)

    print("\nBASELINE FEATURE EXTRACTION COMPLETE")
    print(f"Images exported: {len(features)}")
    print(f"Errors: {len(errors)}")
    print(f"Excel file: {EXCEL_PATH}")
    print(f"CSV file: {CSV_PATH}")
    print("\nClass counts:")
    print(counts.to_string(index=False))

    if errors:
        print("Check the 'File Bermasalah' sheet for images that could not be processed.")


if __name__ == "__main__":
    main()
