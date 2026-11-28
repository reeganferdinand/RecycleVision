"""
=========================================
Module Name : dataset_statistics.py

Purpose:
Calculate statistical summaries and
class imbalance metrics for the
RecycleVision garbage image dataset.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from pathlib import Path

import numpy as np


# =========================================
# Configuration
# =========================================

DATASET_PATH = Path("data/raw/garbage_classification")

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# =========================================
# Get Class Counts
# =========================================

def get_class_counts():
    """
    Count valid image files in each class.
    """

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH.resolve()}"
        )

    class_counts = {}

    class_folders = sorted(
        folder
        for folder in DATASET_PATH.iterdir()
        if folder.is_dir()
    )

    for class_folder in class_folders:

        count = sum(
            1
            for file in class_folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in VALID_EXTENSIONS
        )

        class_counts[class_folder.name] = count

    return class_counts


# =========================================
# Dataset Statistics
# =========================================

def calculate_statistics(class_counts):
    """
    Calculate descriptive statistics for
    the class distribution.
    """

    counts = np.array(
        list(class_counts.values()),
        dtype=np.float64
    )

    total_images = int(counts.sum())
    total_classes = len(counts)

    mean_count = counts.mean()
    median_count = np.median(counts)
    std_count = counts.std()
    variance = counts.var()

    coefficient_of_variation = (
        std_count / mean_count
        if mean_count != 0
        else 0
    )

    majority_class = max(
        class_counts,
        key=class_counts.get
    )

    minority_class = min(
        class_counts,
        key=class_counts.get
    )

    majority_count = class_counts[majority_class]
    minority_count = class_counts[minority_class]

    imbalance_ratio = (
        majority_count / minority_count
        if minority_count != 0
        else float("inf")
    )

    majority_percentage = (
        majority_count / total_images
    ) * 100

    minority_percentage = (
        minority_count / total_images
    ) * 100

    return {
        "total_images": total_images,
        "total_classes": total_classes,
        "mean_count": mean_count,
        "median_count": median_count,
        "std_count": std_count,
        "variance": variance,
        "coefficient_of_variation": coefficient_of_variation,
        "majority_class": majority_class,
        "majority_count": majority_count,
        "majority_percentage": majority_percentage,
        "minority_class": minority_class,
        "minority_count": minority_count,
        "minority_percentage": minority_percentage,
        "imbalance_ratio": imbalance_ratio,
    }


# =========================================
# Imbalance Assessment
# =========================================

def assess_imbalance(imbalance_ratio):
    """
    Provide a simple descriptive assessment
    of class imbalance.

    These thresholds are project-level
    descriptive rules, not universal
    statistical standards.
    """

    if imbalance_ratio < 1.5:
        return "Relatively Balanced"

    if imbalance_ratio < 3:
        return "Moderately Imbalanced"

    return "Highly Imbalanced"


# =========================================
# Display Report
# =========================================

def display_statistics(class_counts, stats):
    """
    Print dataset statistics and class
    imbalance analysis.
    """

    print("=" * 65)
    print("RECYCLEVISION DATASET STATISTICAL ANALYSIS")
    print("=" * 65)

    print("\nCLASS DISTRIBUTION")
    print("-" * 65)

    total_images = stats["total_images"]

    for class_name, count in class_counts.items():

        percentage = (
            count / total_images
        ) * 100

        print(
            f"{class_name:<20}"
            f"{count:>6} images "
            f"({percentage:>6.2f}%)"
        )

    print("\nDESCRIPTIVE STATISTICS")
    print("-" * 65)

    print(
        f"Total Images               : "
        f"{stats['total_images']}"
    )

    print(
        f"Total Classes              : "
        f"{stats['total_classes']}"
    )

    print(
        f"Mean Images per Class      : "
        f"{stats['mean_count']:.2f}"
    )

    print(
        f"Median Images per Class    : "
        f"{stats['median_count']:.2f}"
    )

    print(
        f"Standard Deviation         : "
        f"{stats['std_count']:.2f}"
    )

    print(
        f"Variance                   : "
        f"{stats['variance']:.2f}"
    )

    print(
        f"Coefficient of Variation   : "
        f"{stats['coefficient_of_variation']:.2f}"
    )

    print("\nCLASS IMBALANCE ANALYSIS")
    print("-" * 65)

    print(
        f"Majority Class             : "
        f"{stats['majority_class']}"
    )

    print(
        f"Majority Class Images      : "
        f"{stats['majority_count']}"
    )

    print(
        f"Majority Dataset Share     : "
        f"{stats['majority_percentage']:.2f}%"
    )

    print(
        f"Minority Class             : "
        f"{stats['minority_class']}"
    )

    print(
        f"Minority Class Images      : "
        f"{stats['minority_count']}"
    )

    print(
        f"Minority Dataset Share     : "
        f"{stats['minority_percentage']:.2f}%"
    )

    print(
        f"Majority / Minority Ratio  : "
        f"{stats['imbalance_ratio']:.2f}:1"
    )

    assessment = assess_imbalance(
        stats["imbalance_ratio"]
    )

    print(
        f"Imbalance Assessment       : "
        f"{assessment}"
    )

    print("\n" + "=" * 65)
    print("STATISTICAL ANALYSIS COMPLETE")
    print("=" * 65)


# =========================================
# Main
# =========================================

def main():

    class_counts = get_class_counts()

    if not class_counts:
        raise ValueError(
            "No class folders or images were found."
        )

    stats = calculate_statistics(class_counts)

    display_statistics(
        class_counts,
        stats
    )


if __name__ == "__main__":
    main()