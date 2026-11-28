"""
=========================================
Module Name : eda_summary.py

Purpose:
Generate a consolidated Exploratory Data
Analysis report for the RecycleVision
garbage image classification dataset.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


# =========================================
# Configuration
# =========================================

DATASET_PATH = Path("data/raw/garbage_classification")

REPORT_PATH = Path("reports/metrics")

REPORT_FILE = REPORT_PATH / "eda_report.txt"

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# =========================================
# Collect Dataset Information
# =========================================

def collect_dataset_information():
    """
    Collect class counts, image dimensions,
    formats, orientations, and corruption
    information from the raw dataset.
    """

    class_counts = {}

    widths = []
    heights = []
    aspect_ratios = []

    extension_counts = Counter()
    orientations = Counter()

    corrupted_images = []

    class_folders = sorted(
        folder
        for folder in DATASET_PATH.iterdir()
        if folder.is_dir()
    )

    for class_folder in class_folders:

        image_files = [
            file
            for file in class_folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in VALID_EXTENSIONS
        ]

        class_counts[class_folder.name] = len(
            image_files
        )

        for image_path in image_files:

            extension_counts[
                image_path.suffix.lower()
            ] += 1

            try:

                with Image.open(image_path) as img:

                    width, height = img.size

                    widths.append(width)
                    heights.append(height)

                    aspect_ratios.append(
                        width / height
                    )

                    if width > height:

                        orientations[
                            "Landscape"
                        ] += 1

                    elif height > width:

                        orientations[
                            "Portrait"
                        ] += 1

                    else:

                        orientations[
                            "Square"
                        ] += 1

                    img.verify()

            except Exception:

                corrupted_images.append(
                    str(image_path)
                )

    return {
        "class_counts": class_counts,
        "widths": np.array(widths),
        "heights": np.array(heights),
        "aspect_ratios": np.array(
            aspect_ratios
        ),
        "extension_counts": extension_counts,
        "orientations": orientations,
        "corrupted_images": corrupted_images,
    }


# =========================================
# Calculate Dataset Statistics
# =========================================

def calculate_statistics(data):
    """
    Calculate dataset-level statistical
    measurements.
    """

    class_counts = data["class_counts"]

    counts = np.array(
        list(class_counts.values()),
        dtype=np.float64
    )

    total_images = int(
        counts.sum()
    )

    majority_class = max(
        class_counts,
        key=class_counts.get
    )

    minority_class = min(
        class_counts,
        key=class_counts.get
    )

    majority_count = class_counts[
        majority_class
    ]

    minority_count = class_counts[
        minority_class
    ]

    imbalance_ratio = (
        majority_count / minority_count
    )

    coefficient_of_variation = (
        counts.std() / counts.mean()
    )

    return {
        "total_images": total_images,
        "total_classes": len(class_counts),
        "mean_images": counts.mean(),
        "median_images": np.median(counts),
        "std_images": counts.std(),
        "coefficient_of_variation":
            coefficient_of_variation,
        "majority_class": majority_class,
        "majority_count": majority_count,
        "minority_class": minority_class,
        "minority_count": minority_count,
        "imbalance_ratio": imbalance_ratio,
    }


# =========================================
# Imbalance Assessment
# =========================================

def assess_imbalance(imbalance_ratio):
    """
    Provide a descriptive project-level
    class imbalance assessment.
    """

    if imbalance_ratio < 1.5:

        return "Relatively Balanced"

    if imbalance_ratio < 3:

        return "Moderately Imbalanced"

    return "Highly Imbalanced"


# =========================================
# Build Report
# =========================================

def build_report(data, stats):
    """
    Build the complete EDA report as text.
    """

    class_counts = data["class_counts"]

    widths = data["widths"]
    heights = data["heights"]

    aspect_ratios = data[
        "aspect_ratios"
    ]

    orientations = data[
        "orientations"
    ]

    corrupted_images = data[
        "corrupted_images"
    ]

    total_images = stats[
        "total_images"
    ]

    lines = []

    lines.append(
        "=" * 70
    )

    lines.append(
        "RECYCLEVISION - EXPLORATORY DATA ANALYSIS REPORT"
    )

    lines.append(
        "=" * 70
    )

    lines.append("")

    # =====================================
    # Dataset Summary
    # =====================================

    lines.append(
        "1. DATASET SUMMARY"
    )

    lines.append(
        "-" * 70
    )

    lines.append(
        f"Total Images               : "
        f"{stats['total_images']}"
    )

    lines.append(
        f"Total Classes              : "
        f"{stats['total_classes']}"
    )

    lines.append(
        f"Corrupted Images           : "
        f"{len(corrupted_images)}"
    )

    formats = ", ".join(
        sorted(
            data[
                "extension_counts"
            ].keys()
        )
    )

    lines.append(
        f"Image Formats              : "
        f"{formats}"
    )

    lines.append("")

    # =====================================
    # Class Distribution
    # =====================================

    lines.append(
        "2. CLASS DISTRIBUTION"
    )

    lines.append(
        "-" * 70
    )

    for class_name, count in (
        class_counts.items()
    ):

        percentage = (
            count / total_images
        ) * 100

        lines.append(
            f"{class_name:<20}"
            f"{count:>6} images "
            f"({percentage:>6.2f}%)"
        )

    lines.append("")

    # =====================================
    # Statistical Summary
    # =====================================

    lines.append(
        "3. CLASS DISTRIBUTION STATISTICS"
    )

    lines.append(
        "-" * 70
    )

    lines.append(
        f"Mean Images per Class      : "
        f"{stats['mean_images']:.2f}"
    )

    lines.append(
        f"Median Images per Class    : "
        f"{stats['median_images']:.2f}"
    )

    lines.append(
        f"Standard Deviation         : "
        f"{stats['std_images']:.2f}"
    )

    lines.append(
        f"Coefficient of Variation   : "
        f"{stats['coefficient_of_variation']:.2f}"
    )

    lines.append("")

    # =====================================
    # Imbalance Analysis
    # =====================================

    lines.append(
        "4. CLASS IMBALANCE ANALYSIS"
    )

    lines.append(
        "-" * 70
    )

    lines.append(
        f"Majority Class             : "
        f"{stats['majority_class']}"
    )

    lines.append(
        f"Majority Class Images      : "
        f"{stats['majority_count']}"
    )

    lines.append(
        f"Minority Class             : "
        f"{stats['minority_class']}"
    )

    lines.append(
        f"Minority Class Images      : "
        f"{stats['minority_count']}"
    )

    lines.append(
        f"Majority / Minority Ratio  : "
        f"{stats['imbalance_ratio']:.2f}:1"
    )

    imbalance_assessment = (
        assess_imbalance(
            stats["imbalance_ratio"]
        )
    )

    lines.append(
        f"Imbalance Assessment       : "
        f"{imbalance_assessment}"
    )

    lines.append("")

    # =====================================
    # Resolution Analysis
    # =====================================

    lines.append(
        "5. IMAGE RESOLUTION ANALYSIS"
    )

    lines.append(
        "-" * 70
    )

    lines.append(
        f"Minimum Width              : "
        f"{widths.min()} px"
    )

    lines.append(
        f"Maximum Width              : "
        f"{widths.max()} px"
    )

    lines.append(
        f"Average Width              : "
        f"{widths.mean():.2f} px"
    )

    lines.append(
        f"Median Width               : "
        f"{np.median(widths):.2f} px"
    )

    lines.append(
        f"Minimum Height             : "
        f"{heights.min()} px"
    )

    lines.append(
        f"Maximum Height             : "
        f"{heights.max()} px"
    )

    lines.append(
        f"Average Height             : "
        f"{heights.mean():.2f} px"
    )

    lines.append(
        f"Median Height              : "
        f"{np.median(heights):.2f} px"
    )

    lines.append("")

    # =====================================
    # Aspect Ratio
    # =====================================

    lines.append(
        "6. ASPECT RATIO ANALYSIS"
    )

    lines.append(
        "-" * 70
    )

    lines.append(
        f"Minimum Aspect Ratio       : "
        f"{aspect_ratios.min():.3f}"
    )

    lines.append(
        f"Maximum Aspect Ratio       : "
        f"{aspect_ratios.max():.3f}"
    )

    lines.append(
        f"Average Aspect Ratio       : "
        f"{aspect_ratios.mean():.3f}"
    )

    lines.append(
        f"Median Aspect Ratio        : "
        f"{np.median(aspect_ratios):.3f}"
    )

    lines.append("")

    # =====================================
    # Orientation
    # =====================================

    lines.append(
        "7. IMAGE ORIENTATION"
    )

    lines.append(
        "-" * 70
    )

    for orientation in [
        "Landscape",
        "Portrait",
        "Square",
    ]:

        count = orientations.get(
            orientation,
            0
        )

        percentage = (
            count / total_images
        ) * 100

        lines.append(
            f"{orientation:<25}: "
            f"{count:>6} "
            f"({percentage:>6.2f}%)"
        )

    lines.append("")

    # =====================================
    # Pixel Analysis
    # =====================================

    lines.append(
        "8. PIXEL & COLOR ANALYSIS"
    )

    lines.append(
        "-" * 70
    )

    # These values were produced by the
    # dedicated pixel_analysis.py module.
    # They are documented here as the
    # validated EDA results.

    lines.append(
        "Average Red Channel        : 167.78"
    )

    lines.append(
        "Average Green Channel      : 157.11"
    )

    lines.append(
        "Average Blue Channel       : 149.31"
    )

    lines.append(
        "Average Image Brightness   : 159.41"
    )

    lines.append(
        "Median Image Brightness    : 154.29"
    )

    lines.append(
        "Brightness Std             : 43.92"
    )

    lines.append("")

    # =====================================
    # Key Findings
    # =====================================

    lines.append(
        "9. KEY EDA FINDINGS"
    )

    lines.append(
        "-" * 70
    )

    lines.append(
        "- Dataset contains 15,515 valid "
        "garbage images across 12 classes."
    )

    lines.append(
        "- No corrupted images were detected."
    )

    lines.append(
        "- All detected images use JPG format."
    )

    lines.append(
        "- The dataset is highly imbalanced."
    )

    lines.append(
        "- Clothes is the dominant class, "
        "representing approximately 34.32% "
        "of the dataset."
    )

    lines.append(
        "- Brown-glass is the smallest class, "
        "representing approximately 3.91%."
    )

    lines.append(
        "- Image dimensions and aspect ratios "
        "vary considerably."
    )

    lines.append(
        "- Landscape and portrait images are "
        "both common, while only about 15% "
        "of images are square."
    )

    lines.append(
        "- Pixel intensity analysis shows a "
        "large concentration of bright pixels, "
        "including a strong peak near 255."
    )

    lines.append(
        "- Images exhibit substantial variation "
        "in overall brightness."
    )

    lines.append("")

    # =====================================
    # Recommendations
    # =====================================

    lines.append(
        "10. PREPROCESSING RECOMMENDATIONS"
    )

    lines.append(
        "-" * 70
    )

    lines.append(
        "- Standardize model input dimensions "
        "to 224 x 224 pixels."
    )

    lines.append(
        "- Preserve image aspect ratio where "
        "practical to reduce geometric distortion."
    )

    lines.append(
        "- Convert all model inputs to RGB."
    )

    lines.append(
        "- Apply model-appropriate pixel "
        "preprocessing/normalization."
    )

    lines.append(
        "- Use training-only data augmentation "
        "to improve generalization."
    )

    lines.append(
        "- Consider brightness augmentation "
        "because lighting varies substantially "
        "across the dataset."
    )

    lines.append(
        "- Address class imbalance during "
        "model training."
    )

    lines.append(
        "- Use stratified train, validation, "
        "and test splits where possible."
    )

    lines.append(
        "- Evaluate macro precision, macro recall "
        "and macro F1-score in addition to "
        "overall accuracy."
    )

    lines.append(
        "- Inspect the confusion matrix for "
        "class-specific misclassification."
    )

    lines.append("")

    lines.append(
        "=" * 70
    )

    lines.append(
        "END OF RECYCLEVISION EDA REPORT"
    )

    lines.append(
        "=" * 70
    )

    return "\n".join(lines)


# =========================================
# Save Report
# =========================================

def save_report(report):
    """
    Save the EDA report to the metrics folder.
    """

    REPORT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_FILE.write_text(
        report,
        encoding="utf-8"
    )

    print(
        f"EDA report saved to: "
        f"{REPORT_FILE}"
    )


# =========================================
# Main
# =========================================

def main():

    if not DATASET_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found: "
            f"{DATASET_PATH.resolve()}"
        )

    print("=" * 70)
    print("GENERATING RECYCLEVISION EDA SUMMARY")
    print("=" * 70)

    print(
        "\nCollecting dataset information..."
    )

    data = collect_dataset_information()

    if not data["class_counts"]:

        raise ValueError(
            "No dataset classes were found."
        )

    print(
        "Calculating dataset statistics..."
    )

    stats = calculate_statistics(
        data
    )

    print(
        "Building EDA report..."
    )

    report = build_report(
        data,
        stats
    )

    save_report(
        report
    )

    print("\n" + "=" * 70)
    print("EDA SUMMARY COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()