"""
=========================================
Module Name : image_preprocessing.py

Purpose:
Load, validate and preprocess images
for RecycleVision model inference.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image


# =========================================
# Configuration
# =========================================

IMAGE_SIZE = (224, 224)

SUPPORTED_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
)


# =========================================
# Validate Image
# =========================================

def validate_image(image_path):
    """
    Validate image existence and format.
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found:\n{image_path}"
        )

    if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            "Unsupported image format.\n"
            f"Supported formats: {SUPPORTED_EXTENSIONS}"
        )

    return image_path


# =========================================
# Load Image
# =========================================

def load_image(image_path):
    """
    Load image using Pillow.
    """

    image_path = validate_image(image_path)

    image = Image.open(image_path)

    image = image.convert("RGB")

    return image


# =========================================
# Resize Image
# =========================================

def resize_image(image):
    """
    Resize image to model input size.
    """

    return image.resize(IMAGE_SIZE)


# =========================================
# Convert to Tensor
# =========================================

def image_to_array(image):
    """
    Convert PIL image to float32 NumPy array.
    """

    image_array = np.asarray(
        image,
        dtype=np.float32,
    )

    return image_array


# =========================================
# Preprocess Image
# =========================================

def preprocess_image(image_path):
    """
    Complete preprocessing pipeline.

    Returns
    -------
    original_image
        PIL Image

    processed_batch
        Tensor ready for prediction
    """

    original_image = load_image(image_path)

    resized_image = resize_image(
        original_image
    )

    image_array = image_to_array(
        resized_image
    )

    batch = np.expand_dims(
        image_array,
        axis=0,
    )

    return (
        original_image,
        tf.convert_to_tensor(batch),
    )


# =========================================
# Image Information
# =========================================

def get_image_information(image_path):
    """
    Return basic image metadata.
    """

    image = load_image(image_path)

    return {
        "filename": Path(image_path).name,
        "width": image.width,
        "height": image.height,
        "mode": image.mode,
    }


# =========================================
# Validation
# =========================================

def validate_preprocessing(image_path):
    """
    Validate preprocessing pipeline.
    """

    print("=" * 70)
    print("RECYCLEVISION IMAGE PREPROCESSING VALIDATION")
    print("=" * 70)

    info = get_image_information(
        image_path
    )

    original_image, batch = preprocess_image(
        image_path
    )

    print()

    print(f"Image            : {info['filename']}")
    print(f"Original Size    : {info['width']} x {info['height']}")
    print(f"Image Mode       : {info['mode']}")

    print()

    print(f"Batch Shape      : {batch.shape}")
    print(f"Data Type        : {batch.dtype}")

    print(
        f"Minimum Pixel    : {tf.reduce_min(batch).numpy():.2f}"
    )

    print(
        f"Maximum Pixel    : {tf.reduce_max(batch).numpy():.2f}"
    )

    print()

    print("Validation Status : PASSED")

    print("=" * 70)


# =========================================
# Main
# =========================================

def main():

    sample_image = input(
        "\nEnter image path: "
    ).strip()

    validate_preprocessing(
        sample_image
    )


if __name__ == "__main__":
    main()