"""
=========================================
Module Name : resolution_analysis.py

Purpose:
Analyze image dimensions, resolution,
orientation, and aspect ratios in the
RecycleVision dataset.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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
    ".webp",
}


# =========================================
# Collect Image Metadata
# =========================================

def collect_image_metadata():
    """
    Collect width, height, pixel count,
    aspect ratio, orientation, and resolution
    for every image in the dataset.
    """

    widths = []
    heights = []
    pixel_counts = []
    aspect_ratios = []
    resolutions = []
    orientations = Counter()

    image_paths = sorted(
        file
        for file in DATASET_PATH.rglob("*")
        if file.is_file()
        and file.suffix.lower() in VALID_EXTENSIONS
    )

    for image_path in image_paths:

        with Image.open(image_path) as img:

            width, height = img.size

        widths.append(width)
        heights.append(height)

        pixel_counts.append(
            width * height
        )

        aspect_ratios.append(
            width / height
        )

        resolutions.append(
            (width, height)
        )

        if width > height:
            orientations["Landscape"] += 1

        elif height > width:
            orientations["Portrait"] += 1

        else:
            orientations["Square"] += 1

    return {
        "widths": np.array(widths),
        "heights": np.array(heights),
        "pixel_counts": np.array(pixel_counts),
        "aspect_ratios": np.array(aspect_ratios),
        "resolutions": resolutions,
        "orientations": orientations,
    }


# =========================================
# Statistical Summary
# =========================================

def display_resolution_statistics(metadata):
    """
    Print image dimension and aspect-ratio
    statistics.
    """

    widths = metadata["widths"]
    heights = metadata["heights"]
    pixel_counts = metadata["pixel_counts"]
    aspect_ratios = metadata["aspect_ratios"]

    resolution_counts = Counter(
        metadata["resolutions"]
    )

    orientations = metadata["orientations"]

    total_images = len(widths)

    print("=" * 65)
    print("RECYCLEVISION IMAGE RESOLUTION ANALYSIS")
    print("=" * 65)

    print("\nIMAGE DIMENSION STATISTICS")
    print("-" * 65)

    print(f"Total Images               : {total_images}")

    print(
        f"Minimum Width              : "
        f"{widths.min()} px"
    )

    print(
        f"Maximum Width              : "
        f"{widths.max()} px"
    )

    print(
        f"Average Width              : "
        f"{widths.mean():.2f} px"
    )

    print(
        f"Median Width               : "
        f"{np.median(widths):.2f} px"
    )

    print(
        f"Minimum Height             : "
        f"{heights.min()} px"
    )

    print(
        f"Maximum Height             : "
        f"{heights.max()} px"
    )

    print(
        f"Average Height             : "
        f"{heights.mean():.2f} px"
    )

    print(
        f"Median Height              : "
        f"{np.median(heights):.2f} px"
    )

    print("\nPIXEL COUNT STATISTICS")
    print("-" * 65)

    print(
        f"Minimum Pixel Count        : "
        f"{pixel_counts.min():,}"
    )

    print(
        f"Maximum Pixel Count        : "
        f"{pixel_counts.max():,}"
    )

    print(
        f"Average Pixel Count        : "
        f"{pixel_counts.mean():,.2f}"
    )

    print(
        f"Median Pixel Count         : "
        f"{np.median(pixel_counts):,.2f}"
    )

    print("\nASPECT RATIO STATISTICS")
    print("-" * 65)

    print(
        f"Minimum Aspect Ratio       : "
        f"{aspect_ratios.min():.3f}"
    )

    print(
        f"Maximum Aspect Ratio       : "
        f"{aspect_ratios.max():.3f}"
    )

    print(
        f"Average Aspect Ratio       : "
        f"{aspect_ratios.mean():.3f}"
    )

    print(
        f"Median Aspect Ratio        : "
        f"{np.median(aspect_ratios):.3f}"
    )

    print("\nIMAGE ORIENTATION")
    print("-" * 65)

    for orientation in [
        "Landscape",
        "Portrait",
        "Square"
    ]:

        count = orientations.get(
            orientation,
            0
        )

        percentage = (
            count / total_images
        ) * 100

        print(
            f"{orientation:<25}: "
            f"{count:>6} "
            f"({percentage:>6.2f}%)"
        )

    print("\nMOST COMMON RESOLUTIONS")
    print("-" * 65)

    for (
        width,
        height
    ), count in resolution_counts.most_common(10):

        percentage = (
            count / total_images
        ) * 100

        print(
            f"{width:>5} x {height:<5} : "
            f"{count:>5} images "
            f"({percentage:>6.2f}%)"
        )

    print("\n" + "=" * 65)
    print("RESOLUTION ANALYSIS COMPLETE")
    print("=" * 65)


# =========================================
# Width Distribution
# =========================================

def plot_width_distribution(widths):

    plt.figure(figsize=(10, 6))

    plt.hist(
        widths,
        bins=40,
        edgecolor="black"
    )

    plt.title(
        "RecycleVision - Image Width Distribution"
    )

    plt.xlabel("Image Width (pixels)")
    plt.ylabel("Number of Images")

    plt.tight_layout()

    output_path = (
        REPORT_PATH
        / "image_width_distribution.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Width distribution saved to: "
        f"{output_path}"
    )


# =========================================
# Height Distribution
# =========================================

def plot_height_distribution(heights):

    plt.figure(figsize=(10, 6))

    plt.hist(
        heights,
        bins=40,
        edgecolor="black"
    )

    plt.title(
        "RecycleVision - Image Height Distribution"
    )

    plt.xlabel("Image Height (pixels)")
    plt.ylabel("Number of Images")

    plt.tight_layout()

    output_path = (
        REPORT_PATH
        / "image_height_distribution.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Height distribution saved to: "
        f"{output_path}"
    )


# =========================================
# Aspect Ratio Distribution
# =========================================

def plot_aspect_ratio_distribution(
    aspect_ratios
):

    plt.figure(figsize=(10, 6))

    plt.hist(
        aspect_ratios,
        bins=40,
        edgecolor="black"
    )

    plt.axvline(
        x=1.0,
        linestyle="--",
        label="Square (1:1)"
    )

    plt.title(
        "RecycleVision - Aspect Ratio Distribution"
    )

    plt.xlabel("Aspect Ratio (Width / Height)")
    plt.ylabel("Number of Images")

    plt.legend()

    plt.tight_layout()

    output_path = (
        REPORT_PATH
        / "aspect_ratio_distribution.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Aspect ratio distribution saved to: "
        f"{output_path}"
    )


# =========================================
# Orientation Distribution
# =========================================

def plot_orientation_distribution(
    orientations
):

    labels = [
        "Landscape",
        "Portrait",
        "Square"
    ]

    values = [
        orientations.get(label, 0)
        for label in labels
    ]

    plt.figure(figsize=(8, 6))

    bars = plt.bar(
        labels,
        values
    )

    plt.title(
        "RecycleVision - Image Orientation Distribution"
    )

    plt.xlabel("Orientation")
    plt.ylabel("Number of Images")

    for bar, count in zip(
        bars,
        values
    ):

        plt.text(
            bar.get_x()
            + bar.get_width() / 2,
            bar.get_height() + 50,
            str(count),
            ha="center"
        )

    plt.tight_layout()

    output_path = (
        REPORT_PATH
        / "orientation_distribution.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Orientation distribution saved to: "
        f"{output_path}"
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

    REPORT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        "Collecting image metadata..."
    )

    metadata = collect_image_metadata()

    if len(metadata["widths"]) == 0:
        raise ValueError(
            "No valid images found."
        )

    display_resolution_statistics(
        metadata
    )

    print(
        "\nGenerating resolution "
        "visualizations...\n"
    )

    plot_width_distribution(
        metadata["widths"]
    )

    plot_height_distribution(
        metadata["heights"]
    )

    plot_aspect_ratio_distribution(
        metadata["aspect_ratios"]
    )

    plot_orientation_distribution(
        metadata["orientations"]
    )


if __name__ == "__main__":
    main()