"""
=========================================
Module Name : visualize_dataset.py

Purpose:
Perform exploratory data analysis and
visualize the RecycleVision image dataset.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from pathlib import Path
import random

import matplotlib.pyplot as plt
from PIL import Image


# =========================================
# Configuration
# =========================================

DATASET_PATH = Path("data/raw/garbage_classification")
REPORT_PATH = Path("reports/figures")

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# =========================================
# Helper Functions
# =========================================

def get_class_counts():
    """
    Return image count for each garbage class.
    """

    class_counts = {}

    class_folders = sorted(
        folder
        for folder in DATASET_PATH.iterdir()
        if folder.is_dir()
    )

    for class_folder in class_folders:

        image_count = sum(
            1
            for file in class_folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in VALID_EXTENSIONS
        )

        class_counts[class_folder.name] = image_count

    return class_counts


# =========================================
# Class Distribution
# =========================================

def plot_class_distribution(class_counts):
    """
    Create and save a bar chart showing
    the number of images in each class.
    """

    classes = list(class_counts.keys())
    counts = list(class_counts.values())

    plt.figure(figsize=(12, 6))

    bars = plt.bar(classes, counts)

    plt.title(
        "RecycleVision - Garbage Class Distribution",
        fontsize=14
    )

    plt.xlabel("Garbage Class")
    plt.ylabel("Number of Images")

    plt.xticks(rotation=45, ha="right")

    for bar, count in zip(bars, counts):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 50,
            str(count),
            ha="center",
            fontsize=9
        )

    plt.tight_layout()

    output_path = REPORT_PATH / "class_distribution.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Class distribution chart saved to: "
        f"{output_path}"
    )


# =========================================
# Percentage Distribution
# =========================================

def plot_class_percentage(class_counts):
    """
    Create and save a horizontal chart showing
    each class as a percentage of the dataset.
    """

    total_images = sum(class_counts.values())

    classes = list(class_counts.keys())

    percentages = [
        (count / total_images) * 100
        for count in class_counts.values()
    ]

    plt.figure(figsize=(10, 7))

    bars = plt.barh(classes, percentages)

    plt.title(
        "RecycleVision - Class Distribution (%)",
        fontsize=14
    )

    plt.xlabel("Percentage of Dataset (%)")
    plt.ylabel("Garbage Class")

    for bar, percentage in zip(bars, percentages):

        plt.text(
            bar.get_width() + 0.2,
            bar.get_y() + bar.get_height() / 2,
            f"{percentage:.2f}%",
            va="center",
            fontsize=9
        )

    plt.tight_layout()

    output_path = REPORT_PATH / "class_distribution_percentage.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Class percentage chart saved to: "
        f"{output_path}"
    )


# =========================================
# Sample Images
# =========================================

def plot_sample_images():
    """
    Display one random image from every class
    and save the resulting image grid.
    """

    class_folders = sorted(
        folder
        for folder in DATASET_PATH.iterdir()
        if folder.is_dir()
    )

    fig, axes = plt.subplots(
        3,
        4,
        figsize=(14, 10)
    )

    axes = axes.flatten()

    for ax, class_folder in zip(
        axes,
        class_folders
    ):

        image_files = [
            file
            for file in class_folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in VALID_EXTENSIONS
        ]

        selected_image = random.choice(image_files)

        with Image.open(selected_image) as img:

            image = img.convert("RGB")

            ax.imshow(image)

        display_name = (
            class_folder.name
            .replace("-", " ")
            .title()
        )

        ax.set_title(display_name)
        ax.axis("off")

    plt.suptitle(
        "RecycleVision - Sample Images by Class",
        fontsize=16
    )

    plt.tight_layout()

    output_path = REPORT_PATH / "sample_images.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Sample image grid saved to: "
        f"{output_path}"
    )


# =========================================
# Main EDA
# =========================================

def run_eda():
    """
    Run RecycleVision exploratory data analysis.
    """

    if not DATASET_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found: "
            f"{DATASET_PATH.resolve()}"
        )

    REPORT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("RECYCLEVISION EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    class_counts = get_class_counts()

    total_images = sum(class_counts.values())

    print(f"\nTotal Images : {total_images}")
    print(f"Total Classes: {len(class_counts)}")

    print("\nClass Distribution:")

    for class_name, count in class_counts.items():

        percentage = (
            count / total_images
        ) * 100

        print(
            f"{class_name:<20}"
            f"{count:>6} "
            f"({percentage:>6.2f}%)"
        )

    print("\nGenerating visualizations...\n")

    plot_class_distribution(class_counts)

    plot_class_percentage(class_counts)

    plot_sample_images()

    print("\n" + "=" * 60)
    print("EDA COMPLETE")
    print("=" * 60)


# =========================================
# Main
# =========================================

if __name__ == "__main__":
    run_eda()