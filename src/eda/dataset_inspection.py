"""
=========================================
Module Name : dataset_inspection.py

Purpose:
Inspect the raw RecycleVision garbage
image dataset before preprocessing.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from pathlib import Path
from collections import Counter

from PIL import Image


# =========================================
# Configuration
# =========================================

DATASET_PATH = Path("data/raw/garbage_classification")

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# =========================================
# Dataset Inspection
# =========================================

def inspect_dataset():
    """
    Inspect classes, image counts, formats,
    dimensions, and corrupted image files.
    """

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_PATH.resolve()}"
        )

    class_folders = sorted(
        folder
        for folder in DATASET_PATH.iterdir()
        if folder.is_dir()
    )

    print("=" * 60)
    print("RECYCLEVISION DATASET INSPECTION")
    print("=" * 60)

    print(f"\nDataset Path : {DATASET_PATH.resolve()}")
    print(f"Total Classes: {len(class_folders)}")

    print("\nClasses:")
    for folder in class_folders:
        print(f" - {folder.name}")

    class_counts = {}
    extension_counts = Counter()
    dimension_counts = Counter()
    corrupted_images = []

    print("\n" + "=" * 60)
    print("IMAGE COUNT BY CLASS")
    print("=" * 60)

    for class_folder in class_folders:

        image_files = [
            file
            for file in class_folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in VALID_EXTENSIONS
        ]

        class_counts[class_folder.name] = len(image_files)

        print(
            f"{class_folder.name:<20} "
            f"{len(image_files):>6} images"
        )

        for image_path in image_files:

            extension_counts[image_path.suffix.lower()] += 1

            try:
                with Image.open(image_path) as img:
                    dimension_counts[img.size] += 1
                    img.verify()

            except Exception:
                corrupted_images.append(image_path)

    total_images = sum(class_counts.values())

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print(f"Total Classes : {len(class_counts)}")
    print(f"Total Images  : {total_images}")

    if class_counts:
        largest_class = max(
            class_counts,
            key=class_counts.get
        )

        smallest_class = min(
            class_counts,
            key=class_counts.get
        )

        print(
            f"Largest Class : {largest_class} "
            f"({class_counts[largest_class]} images)"
        )

        print(
            f"Smallest Class: {smallest_class} "
            f"({class_counts[smallest_class]} images)"
        )

    print("\nImage Formats:")

    for extension, count in extension_counts.items():
        print(f"{extension:<10} {count}")

    print("\nMost Common Image Dimensions:")

    for dimension, count in dimension_counts.most_common(10):
        print(
            f"{dimension[0]} x {dimension[1]:<8} "
            f"{count} images"
        )

    print("\nCorrupted Images:")

    if corrupted_images:

        for image in corrupted_images:
            print(image)

        print(
            f"\nTotal Corrupted Images: "
            f"{len(corrupted_images)}"
        )

    else:
        print("No corrupted images detected.")

    print("\n" + "=" * 60)
    print("INSPECTION COMPLETE")
    print("=" * 60)


# =========================================
# Main
# =========================================

if __name__ == "__main__":
    inspect_dataset()