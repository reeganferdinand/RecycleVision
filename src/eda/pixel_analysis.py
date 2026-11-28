"""
=========================================
Module Name : pixel_analysis.py

Purpose:
Analyze RGB channels, pixel intensity,
and image brightness characteristics
of the RecycleVision dataset.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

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

ANALYSIS_SIZE = (64, 64)


# =========================================
# Collect Pixel Statistics
# =========================================

def collect_pixel_statistics():
    """
    Resize images to a small analysis size
    and collect RGB and brightness statistics.

    The resizing here is only for EDA and
    does not modify the original dataset.
    """

    image_paths = sorted(
        file
        for file in DATASET_PATH.rglob("*")
        if file.is_file()
        and file.suffix.lower() in VALID_EXTENSIONS
    )

    red_means = []
    green_means = []
    blue_means = []

    brightness_means = []

    red_histogram = np.zeros(256, dtype=np.int64)
    green_histogram = np.zeros(256, dtype=np.int64)
    blue_histogram = np.zeros(256, dtype=np.int64)
    intensity_histogram = np.zeros(256, dtype=np.int64)

    total_images = len(image_paths)

    print(
        f"Analyzing pixel characteristics "
        f"for {total_images} images..."
    )

    for index, image_path in enumerate(
        image_paths,
        start=1
    ):

        with Image.open(image_path) as img:

            img = img.convert("RGB")

            img = img.resize(
                ANALYSIS_SIZE
            )

            image_array = np.asarray(
                img,
                dtype=np.uint8
            )

        red = image_array[:, :, 0]
        green = image_array[:, :, 1]
        blue = image_array[:, :, 2]

        red_means.append(
            red.mean()
        )

        green_means.append(
            green.mean()
        )

        blue_means.append(
            blue.mean()
        )

        # Perceived luminance approximation
        brightness = (
            0.299 * red
            + 0.587 * green
            + 0.114 * blue
        )

        brightness_means.append(
            brightness.mean()
        )

        red_histogram += np.bincount(
            red.ravel(),
            minlength=256
        )

        green_histogram += np.bincount(
            green.ravel(),
            minlength=256
        )

        blue_histogram += np.bincount(
            blue.ravel(),
            minlength=256
        )

        intensity_values = np.clip(
            np.rint(brightness),
            0,
            255
        ).astype(np.uint8)

        intensity_histogram += np.bincount(
            intensity_values.ravel(),
            minlength=256
        )

        if (
            index % 2000 == 0
            or index == total_images
        ):
            print(
                f"Processed "
                f"{index}/{total_images} images"
            )

    return {
        "red_means": np.array(red_means),
        "green_means": np.array(green_means),
        "blue_means": np.array(blue_means),
        "brightness_means": np.array(
            brightness_means
        ),
        "red_histogram": red_histogram,
        "green_histogram": green_histogram,
        "blue_histogram": blue_histogram,
        "intensity_histogram": intensity_histogram,
    }


# =========================================
# Display Statistics
# =========================================

def display_pixel_statistics(stats):
    """
    Display RGB and brightness summary
    statistics.
    """

    print("\n" + "=" * 65)
    print("RECYCLEVISION PIXEL & COLOR ANALYSIS")
    print("=" * 65)

    print("\nAVERAGE RGB CHANNEL VALUES")
    print("-" * 65)

    print(
        f"Red Channel Mean           : "
        f"{stats['red_means'].mean():.2f}"
    )

    print(
        f"Green Channel Mean         : "
        f"{stats['green_means'].mean():.2f}"
    )

    print(
        f"Blue Channel Mean          : "
        f"{stats['blue_means'].mean():.2f}"
    )

    print("\nRGB CHANNEL STANDARD DEVIATION")
    print("-" * 65)

    print(
        f"Red Channel Std            : "
        f"{stats['red_means'].std():.2f}"
    )

    print(
        f"Green Channel Std          : "
        f"{stats['green_means'].std():.2f}"
    )

    print(
        f"Blue Channel Std           : "
        f"{stats['blue_means'].std():.2f}"
    )

    brightness = stats["brightness_means"]

    print("\nIMAGE BRIGHTNESS STATISTICS")
    print("-" * 65)

    print(
        f"Minimum Mean Brightness    : "
        f"{brightness.min():.2f}"
    )

    print(
        f"Maximum Mean Brightness    : "
        f"{brightness.max():.2f}"
    )

    print(
        f"Average Mean Brightness    : "
        f"{brightness.mean():.2f}"
    )

    print(
        f"Median Mean Brightness     : "
        f"{np.median(brightness):.2f}"
    )

    print(
        f"Brightness Std             : "
        f"{brightness.std():.2f}"
    )

    print("\n" + "=" * 65)
    print("PIXEL & COLOR ANALYSIS COMPLETE")
    print("=" * 65)


# =========================================
# RGB Histogram
# =========================================

def plot_rgb_histogram(stats):
    """
    Plot aggregate RGB pixel distributions.
    """

    pixel_values = np.arange(256)

    plt.figure(figsize=(11, 6))

    plt.plot(
        pixel_values,
        stats["red_histogram"],
        label="Red"
    )

    plt.plot(
        pixel_values,
        stats["green_histogram"],
        label="Green"
    )

    plt.plot(
        pixel_values,
        stats["blue_histogram"],
        label="Blue"
    )

    plt.title(
        "RecycleVision - RGB Pixel Distribution"
    )

    plt.xlabel("Pixel Intensity")
    plt.ylabel("Pixel Frequency")

    plt.legend()

    plt.tight_layout()

    output_path = (
        REPORT_PATH
        / "rgb_pixel_distribution.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"RGB distribution saved to: "
        f"{output_path}"
    )


# =========================================
# Pixel Intensity Histogram
# =========================================

def plot_intensity_histogram(stats):
    """
    Plot aggregate luminance/pixel intensity
    distribution.
    """

    pixel_values = np.arange(256)

    plt.figure(figsize=(11, 6))

    plt.plot(
        pixel_values,
        stats["intensity_histogram"]
    )

    plt.title(
        "RecycleVision - Pixel Intensity Distribution"
    )

    plt.xlabel("Pixel Intensity")
    plt.ylabel("Pixel Frequency")

    plt.tight_layout()

    output_path = (
        REPORT_PATH
        / "pixel_intensity_distribution.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Pixel intensity distribution "
        f"saved to: {output_path}"
    )


# =========================================
# Brightness Distribution
# =========================================

def plot_brightness_distribution(stats):
    """
    Plot mean image brightness distribution.
    """

    plt.figure(figsize=(10, 6))

    plt.hist(
        stats["brightness_means"],
        bins=40,
        edgecolor="black"
    )

    plt.title(
        "RecycleVision - Image Brightness Distribution"
    )

    plt.xlabel(
        "Mean Image Brightness"
    )

    plt.ylabel(
        "Number of Images"
    )

    plt.tight_layout()

    output_path = (
        REPORT_PATH
        / "brightness_distribution.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Brightness distribution saved to: "
        f"{output_path}"
    )


# =========================================
# Mean RGB Distribution
# =========================================

def plot_mean_rgb_distribution(stats):
    """
    Compare image-level average RGB values.
    """

    plt.figure(figsize=(11, 6))

    plt.hist(
        stats["red_means"],
        bins=40,
        alpha=0.5,
        label="Red"
    )

    plt.hist(
        stats["green_means"],
        bins=40,
        alpha=0.5,
        label="Green"
    )

    plt.hist(
        stats["blue_means"],
        bins=40,
        alpha=0.5,
        label="Blue"
    )

    plt.title(
        "RecycleVision - Mean RGB Distribution"
    )

    plt.xlabel(
        "Mean Channel Intensity"
    )

    plt.ylabel(
        "Number of Images"
    )

    plt.legend()

    plt.tight_layout()

    output_path = (
        REPORT_PATH
        / "mean_rgb_distribution.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Mean RGB distribution saved to: "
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

    stats = collect_pixel_statistics()

    display_pixel_statistics(
        stats
    )

    print(
        "\nGenerating pixel "
        "visualizations...\n"
    )

    plot_rgb_histogram(stats)

    plot_intensity_histogram(stats)

    plot_brightness_distribution(stats)

    plot_mean_rgb_distribution(stats)


if __name__ == "__main__":
    main()