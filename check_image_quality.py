
from pathlib import Path
from PIL import Image

dataset_dir = Path(__file__).resolve().parent / "dataset"
fish_classes = ["patin", "gabus", "lele"]
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

print("IMAGE QUALITY CHECK")
print("-" * 40)

total_images = 0
valid_images = 0
invalid_images = []

for fish_class in fish_classes:
    class_folder = dataset_dir / fish_class
    class_valid = 0

    if not class_folder.exists():
        print(f"{fish_class.capitalize()}: folder not found")
        continue

    for image_path in class_folder.iterdir():
        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in image_extensions:
            continue

        total_images += 1

        try:
            with Image.open(image_path) as image:
                image.verify()
            valid_images += 1
            class_valid += 1
        except Exception:
            invalid_images.append(str(image_path))

    print(f"{fish_class.capitalize()}: {class_valid} readable images")

print("-" * 40)
print(f"Total images checked: {total_images}")
print(f"Readable images: {valid_images}")
print(f"Unreadable images: {len(invalid_images)}")

if invalid_images:
    print("\nUnreadable files:")
    for file_path in invalid_images:
        print(file_path)
