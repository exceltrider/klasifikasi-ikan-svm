
from pathlib import Path

dataset_dir = Path(__file__).resolve().parent / "dataset"
fish_classes = ["patin", "gabus", "lele"]
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

print("FISH DATASET INSPECTION")
print("-" * 30)

total_images = 0

for fish_class in fish_classes:
    class_folder = dataset_dir / fish_class

    if not class_folder.exists():
        print(f"{fish_class.capitalize()}: folder not found")
        continue

    image_files = [
        file for file in class_folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in image_extensions
    ]

    image_count = len(image_files)
    print(f"{fish_class.capitalize()}: {image_count} images")
    total_images += image_count

print("-" * 30)
print(f"Total images: {total_images}")
