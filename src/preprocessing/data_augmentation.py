"""
=========================================
Module Name : data_augmentation.py

Purpose:
Define and validate training-time image
augmentation for the RecycleVision
classification models.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf

from src.preprocessing.data_loader import (
    load_datasets,
)


# =========================================
# Configuration
# =========================================

REPORT_PATH = Path("reports/figures")

RANDOM_SEED = 42


# =========================================
# Augmentation Pipeline
# =========================================

def create_augmentation_pipeline():
    """
    Create the augmentation layers used
    only during model training.
    """

    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip(
                "horizontal",
                seed=RANDOM_SEED,
            ),

            tf.keras.layers.RandomRotation(
                factor=0.08,
                fill_mode="reflect",
                seed=RANDOM_SEED,
            ),

            tf.keras.layers.RandomZoom(
                height_factor=(-0.10, 0.10),
                width_factor=(-0.10, 0.10),
                fill_mode="reflect",
                seed=RANDOM_SEED,
            ),

            tf.keras.layers.RandomTranslation(
                height_factor=0.08,
                width_factor=0.08,
                fill_mode="reflect",
                seed=RANDOM_SEED,
            ),

            tf.keras.layers.RandomContrast(
                factor=0.10,
                seed=RANDOM_SEED,
            ),

            tf.keras.layers.RandomBrightness(
                factor=0.10,
                value_range=(0.0, 255.0),
                seed=RANDOM_SEED,
            ),
        ],
        name="data_augmentation",
    )

    return augmentation


# =========================================
# Visual Validation
# =========================================

def visualize_augmentation(
    train_dataset,
    augmentation,
):
    """
    Generate multiple augmented versions
    of one training image.
    """

    REPORT_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    for images, labels in train_dataset.take(1):

        original_image = images[0]

        plt.figure(
            figsize=(12, 8)
        )

        # Original image
        ax = plt.subplot(2, 4, 1)

        ax.imshow(
            tf.cast(
                original_image,
                tf.uint8,
            )
        )

        ax.set_title("Original")
        ax.axis("off")

        # Seven augmented versions
        for index in range(2, 9):

            augmented_image = augmentation(
                tf.expand_dims(
                    original_image,
                    axis=0,
                ),
                training=True,
            )[0]

            augmented_image = tf.clip_by_value(
                augmented_image,
                0.0,
                255.0,
            )

            ax = plt.subplot(
                2,
                4,
                index,
            )

            ax.imshow(
                tf.cast(
                    augmented_image,
                    tf.uint8,
                )
            )

            ax.set_title(
                f"Augmented {index - 1}"
            )

            ax.axis("off")

        plt.suptitle(
            "RecycleVision - Training Data Augmentation",
            fontsize=15,
        )

        plt.tight_layout()

        output_path = (
            REPORT_PATH
            / "data_augmentation_samples.png"
        )

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

        print(
            f"Augmentation visualization "
            f"saved to: {output_path}"
        )


# =========================================
# Validate Augmentation
# =========================================

def validate_augmentation(
    train_dataset,
    augmentation,
):
    """
    Validate augmented image shape,
    dtype, and pixel range.
    """

    print("=" * 70)
    print("RECYCLEVISION DATA AUGMENTATION VALIDATION")
    print("=" * 70)

    for images, labels in train_dataset.take(1):

        augmented_images = augmentation(
            images,
            training=True,
        )

        augmented_images = tf.clip_by_value(
            augmented_images,
            0.0,
            255.0,
        )

        print(
            f"\nOriginal Batch Shape   : "
            f"{images.shape}"
        )

        print(
            f"Augmented Batch Shape  : "
            f"{augmented_images.shape}"
        )

        print(
            f"Original Data Type     : "
            f"{images.dtype}"
        )

        print(
            f"Augmented Data Type    : "
            f"{augmented_images.dtype}"
        )

        print(
            f"Minimum Pixel Value    : "
            f"{tf.reduce_min(augmented_images).numpy():.2f}"
        )

        print(
            f"Maximum Pixel Value    : "
            f"{tf.reduce_max(augmented_images).numpy():.2f}"
        )

        print(
            f"Labels Unchanged       : "
            f"{labels.shape == (images.shape[0],)}"
        )

    print("\nAugmentation Operations:")
    print(" - Horizontal Flip")
    print(" - Rotation")
    print(" - Zoom")
    print(" - Translation")
    print(" - Contrast")
    print(" - Brightness")

    print("\n" + "=" * 70)
    print("DATA AUGMENTATION VALIDATION COMPLETE")
    print("=" * 70)


# =========================================
# Main
# =========================================

def main():

    (
        train_dataset,
        _,
        _,
        _,
    ) = load_datasets()

    augmentation = (
        create_augmentation_pipeline()
    )

    validate_augmentation(
        train_dataset,
        augmentation,
    )

    visualize_augmentation(
        train_dataset,
        augmentation,
    )


if __name__ == "__main__":
    main()