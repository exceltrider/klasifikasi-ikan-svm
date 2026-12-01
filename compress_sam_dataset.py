from pathlib import Path
from PIL import Image

PROJECT_DIR = Path(r"D:\\Project\\Klasifikasi Ikan SVM")
INPUT_DIR = PROJECT_DIR / "dataset_sam_v2"
OUTPUT_DIR = PROJECT_DIR / "dataset_sam_compressed"
MAX_SIDE = 1200


def resize_image(image, max_side):
    width, height = image.size
    longest = max(width, height)
    if longest <= max_side:
        return image.copy(), False
    scale = max_side / longest
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS), True


def main():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input folder not found: {INPUT_DIR}")

    extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    files = sorted(p for p in INPUT_DIR.rglob("*")
                   if p.is_file() and p.suffix.lower() in extensions)
    if not files:
        raise RuntimeError(f"No images found in {INPUT_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    saved = resized_count = failed = 0
    bytes_before = bytes_after = 0

    print(f"Images found: {len(files)}")
    print(f"Input : {INPUT_DIR}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Longest side target: {MAX_SIDE}px")
    print("Original images will not be modified.\n")

    for number, source_path in enumerate(files, start=1):
        relative = source_path.relative_to(INPUT_DIR)
        destination = (OUTPUT_DIR / relative).with_suffix(".png")
        try:
            with Image.open(source_path) as source:
                image = source.convert("RGBA")
                original_size = image.size
                output, was_resized = resize_image(image, MAX_SIDE)
                destination.parent.mkdir(parents=True, exist_ok=True)
                output.save(destination, format="PNG", optimize=True, compress_level=9)

            saved += 1
            resized_count += int(was_resized)
            bytes_before += source_path.stat().st_size
            bytes_after += destination.stat().st_size
            print(f"[{number}/{len(files)}] {relative}: "
                  f"{original_size[0]}x{original_size[1]} -> "
                  f"{output.size[0]}x{output.size[1]}")
        except Exception as error:
            failed += 1
            print(f"[ERROR] {source_path}: {error}")

    print("\nCOMPRESSION SUMMARY")
    print(f"Processed successfully: {saved}")
    print(f"Resized: {resized_count}")
    print(f"Failed: {failed}")
    print(f"Original size: {bytes_before / (1024 * 1024):.2f} MB")
    print(f"New size: {bytes_after / (1024 * 1024):.2f} MB")
    if bytes_before:
        print(f"Size change: {(1 - bytes_after / bytes_before) * 100:.1f}%")
    print(f"Output folder: {OUTPUT_DIR}")
    print("Transparency preserved; original files untouched.")


if __name__ == "__main__":
    main()
