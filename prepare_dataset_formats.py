# Konversi otomatis gambar .avif/.jfif di folder dataset/ menjadi .jpg

from pathlib import Path
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"
CONVERT_EXTS = {".avif", ".jfif", ".tif", ".tiff"}


def main():
    converted = 0
    for cls in ("patin", "gabus", "lele"):
        folder = DATASET_DIR / cls
        if not folder.exists():
            continue
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in CONVERT_EXTS:
                continue
            target = path.with_suffix(".jpg")
            counter = 1
            while target.exists():
                target = path.with_name(f"{path.stem}_{counter}.jpg")
                counter += 1
            try:
                with Image.open(path) as im:
                    im.convert("RGB").save(target, format="JPEG", quality=95)
                path.unlink()
                converted += 1
                print(f"[CONVERTED] {path.name} -> {target.name}")
            except Exception as exc:
                print(f"[ERROR] Gagal konversi {path.name}: {exc}")

    if converted == 0:
        print("Semua format gambar di dataset/ sudah kompatibel (.jpg/.png/.webp/.bmp).")
    else:
        print(f"Total file dikonversi ke .jpg: {converted}")


if __name__ == "__main__":
    main()
