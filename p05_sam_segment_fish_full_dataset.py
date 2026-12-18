# Segmentasi foto ikan di dataset/ menjadi PNG transparan di dataset_sam_v2/
# Otomatis memakai SAM 2.1 jika tersedia, atau GrabCut OpenCV sebagai cadangan

from pathlib import Path
import cv2
import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "dataset"
OUTPUT_DIR = PROJECT_DIR / "dataset_sam_v2"
MODEL_NAME = "sam2.1_b.pt"
CLASS_NAMES = ("patin", "gabus", "lele")
PREVIEW_WIDTH = 1100
PREVIEW_HEIGHT = 760


def try_load_sam():
    """Try loading SAM 2.1; return None gracefully if unavailable or blocked by Windows SAC."""
    try:
        from ultralytics import SAM

        return SAM(str(PROJECT_DIR / MODEL_NAME))
    except Exception as exc:
        print(f"[INFO] SAM 2.1 tidak dapat dimuat ({type(exc).__name__}).")
        print("[INFO] Otomatis beralih ke mode OpenCV GrabCut (bebas blokir DLL Windows Security).")
        return None


def resize_for_preview(image):
    height, width = image.shape[:2]
    scale = min(PREVIEW_WIDTH / width, PREVIEW_HEIGHT / height, 1.0)
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


def select_box(image, title):
    preview, scale = resize_for_preview(image)
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.imshow(title, preview)
    print("Gambar kotak ketat mengelilingi seluruh ikan (termasuk sirip & ekor).")
    print("Tekan ENTER/SPASI untuk lanjut; tekan C atau tutup kotak kosong untuk melewati.")
    roi = cv2.selectROI(title, preview, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(title)
    x, y, width, height = map(int, roi)
    if width <= 0 or height <= 0:
        return None
    return (
        int(round(x / scale)),
        int(round(y / scale)),
        int(round((x + width) / scale)),
        int(round((y + height) / scale)),
    )


def choose_mask_sam(result, box, image_shape):
    if result.masks is None or result.masks.data is None:
        return None

    image_height, image_width = image_shape[:2]
    x1, y1, x2, y2 = box
    box_mask = np.zeros((image_height, image_width), dtype=bool)
    box_mask[max(0, y1) : min(image_height, y2), max(0, x1) : min(image_width, x2)] = True
    box_area = max(1, int(box_mask.sum()))

    best_mask = None
    best_score = -float("inf")
    for raw_mask in result.masks.data.cpu().numpy():
        mask = cv2.resize(
            raw_mask.astype(np.uint8),
            (image_width, image_height),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        area = int(mask.sum())
        if area == 0:
            continue

        inside = int(np.logical_and(mask, box_mask).sum())
        coverage = inside / box_area
        outside_ratio = (area - inside) / area
        score = coverage - 0.65 * outside_ratio

        if area < max(100, int(box_area * 0.03)) or coverage < 0.20:
            continue
        if score > best_score:
            best_score = score
            best_mask = mask

    return best_mask


def segment_with_grabcut(image, box, iterations=5):
    """High-precision OpenCV GrabCut inside user-drawn box (no PyTorch needed)."""
    h, w = image.shape[:2]
    scale = min(1.0, 900.0 / float(max(h, w)))
    if scale < 1.0:
        small = cv2.resize(
            image,
            (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = image.copy()

    sh, sw = small.shape[:2]
    x1, y1, x2, y2 = box
    rx1 = max(1, min(sw - 6, int(round(x1 * scale))))
    ry1 = max(1, min(sh - 6, int(round(y1 * scale))))
    rx2 = max(rx1 + 4, min(sw - 2, int(round(x2 * scale))))
    ry2 = max(ry1 + 4, min(sh - 2, int(round(y2 * scale))))
    rect = (rx1, ry1, rx2 - rx1, ry2 - ry1)

    gc_mask = np.zeros((sh, sw), dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    cv2.grabCut(small, gc_mask, rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)
    fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    # Keep the largest connected foreground component inside the box & clean holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=2)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 100:
        return None

    clean_small = np.zeros((sh, sw), dtype=np.uint8)
    cv2.drawContours(clean_small, [largest], -1, 255, thickness=cv2.FILLED)

    full_mask = cv2.resize(clean_small, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return full_mask


def show_mask(image, mask, box, backend_label):
    preview, scale = resize_for_preview(image)
    small_mask = cv2.resize(
        mask.astype(np.uint8),
        (preview.shape[1], preview.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)

    overlay = preview.copy()
    overlay[small_mask] = (
        0.35 * overlay[small_mask].astype(np.float32)
        + 0.65 * np.array([60, 220, 60], dtype=np.float32)
    ).astype(np.uint8)
    contours, _ = cv2.findContours(
        small_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(overlay, contours, -1, (30, 255, 30), 2)

    x1, y1, x2, y2 = [int(round(v * scale)) for v in box]
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 220, 255), 2)

    bar_text = f"[{backend_label}] Y=Save | N=Skip | R=Redraw | I=Refine | Q=Quit"
    cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 36), (11, 22, 40), -1)
    cv2.putText(
        overlay,
        bar_text,
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return overlay


def save_rgba(image, mask, destination):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    rgba = np.dstack((rgb, mask.astype(np.uint8) * 255))
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba).save(destination)


def get_images():
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = []
    for class_name in CLASS_NAMES:
        folder = INPUT_DIR / class_name
        if not folder.exists():
            print(f"[WARNING] Missing folder: {folder}")
            continue
        images.extend(
            p
            for p in sorted(folder.rglob("*"))
            if p.is_file() and p.suffix.lower() in extensions
        )
    return images


def print_summary(total, saved, skipped, failed):
    print("\n" + "=" * 55)
    print("SEGMENTATION SUMMARY")
    print("=" * 55)
    print(f"Images found   : {total}")
    print(f"Saved this run : {saved}")
    print(f"Skipped        : {skipped}")
    print(f"Failed         : {failed}")
    print(f"Output folder  : {OUTPUT_DIR}")
    print("Original dataset was not modified.")


def main():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Dataset folder not found: {INPUT_DIR}")

    images = get_images()
    if not images:
        raise RuntimeError("No images found inside patin, gabus, or lele folders.")

    pending = [
        p
        for p in images
        if not ((OUTPUT_DIR / p.relative_to(INPUT_DIR)).with_suffix(".png")).exists()
    ]
    print(f"Total gambar di dataset : {len(images)}")
    print(f"Sudah disegmentasi      : {len(images) - len(pending)}")
    print(f"Foto baru perlu diproses: {len(pending)}")
    if not pending:
        print("Semua foto sudah disegmentasi! Lanjut ke tahap kompresi.")
        return

    model = try_load_sam()
    backend_label = "SAM 2.1" if model is not None else "OpenCV GrabCut"
    print(f"Backend aktif: {backend_label}")
    print("Tombol review: Y = save | N = skip | R = redraw | I = refine GrabCut | Q = quit\n")

    saved = skipped = failed = 0
    for index, image_path in enumerate(pending, start=1):
        relative_path = image_path.relative_to(INPUT_DIR)
        output_path = (OUTPUT_DIR / relative_path).with_suffix(".png")

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[ERROR] Tidak bisa membaca: {image_path}")
            failed += 1
            continue

        print(f"\n[{index}/{len(pending)}] {relative_path}")
        gc_iters = 5
        while True:
            box = select_box(image, f"Gambar kotak ikan - {index}/{len(pending)}")
            if box is None:
                print("Dilewati: tidak ada kotak yang dipilih.")
                skipped += 1
                break

            while True:
                try:
                    if model is not None:
                        results = model.predict(
                            source=image, bboxes=[list(box)], verbose=False, save=False
                        )
                        mask = choose_mask_sam(results[0], box, image.shape)
                    else:
                        mask = segment_with_grabcut(image, box, iterations=gc_iters)
                except Exception as error:
                    print(f"[ERROR] Segmentasi gagal: {error}")
                    failed += 1
                    mask = None
                    break

                if mask is None:
                    print("Mask tidak ditemukan. Tekan R untuk gambar ulang atau N untuk skip.")
                    key = ord("r")
                    break

                preview = show_mask(image, mask, box, backend_label)
                review_window = f"Review mask - {index}/{len(pending)}"
                cv2.namedWindow(review_window, cv2.WINDOW_NORMAL)
                cv2.imshow(review_window, preview)
                print("Cek area hijau (harus menutupi ikannya saja):")
                print("Y = save | N = skip | R = redraw box | I = refine (+5 iter) | Q = quit")
                while True:
                    key = cv2.waitKey(0) & 0xFF
                    if key in (ord("y"), ord("Y"), ord("n"), ord("N"), ord("r"), ord("R"), ord("i"), ord("I"), ord("q"), ord("Q")):
                        break
                cv2.destroyWindow(review_window)

                if key in (ord("i"), ord("I")) and model is None:
                    gc_iters += 5
                    print(f"Memperhalus GrabCut ({gc_iters} iterasi)...")
                    continue
                break

            if mask is None and failed > 0:
                break
            if key in (ord("y"), ord("Y")) and mask is not None:
                save_rgba(image, mask, output_path)
                saved += 1
                print(f"[SAVED] {output_path}")
                break
            if key in (ord("r"), ord("R")):
                gc_iters = 5
                continue
            if key in (ord("q"), ord("Q")):
                print("Dihentikan oleh pengguna; hasil yang sudah tersimpan tetap aman.")
                cv2.destroyAllWindows()
                print_summary(len(pending), saved, skipped, failed)
                return
            skipped += 1
            print("Dilewati; tidak disimpan.")
            break

    cv2.destroyAllWindows()
    print_summary(len(pending), saved, skipped, failed)


if __name__ == "__main__":
    main()
