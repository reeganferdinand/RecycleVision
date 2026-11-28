"""
=========================================
Module Name : data_loader.py

Purpose:
Load RecycleVision train, validation,
and test image manifests into optimized
TensorFlow datasets.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from pathlib import Path

import pandas as pd
import tensorflow as tf


# =========================================
# Configuration
# =========================================

PROCESSED_DATA_PATH = Path("data/processed")

TRAIN_CSV = PROCESSED_DATA_PATH / "train_split.csv"
VALIDATION_CSV = PROCESSED_DATA_PATH / "validation_split.csv"
TEST_CSV = PROCESSED_DATA_PATH / "test_split.csv"

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 8

RANDOM_SEED = 42

NUM_PARALLEL_CALLS = 2

PREFETCH_BUFFER_SIZE = 1


# =========================================
# Load Split Manifests
# =========================================

def load_split_manifests():
    """
    Load train, validation, and test
    split CSV files.
    """

    required_files = [
        TRAIN_CSV,
        VALIDATION_CSV,
        TEST_CSV,
    ]

    for file_path in required_files:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Split file not found: "
                f"{file_path.resolve()}"
            )

    train_df = pd.read_csv(TRAIN_CSV)

    validation_df = pd.read_csv(
        VALIDATION_CSV
    )

    test_df = pd.read_csv(TEST_CSV)

    return (
        train_df,
        validation_df,
        test_df,
    )


# =========================================
# Build Class Mapping
# =========================================

def build_class_mapping(train_df):
    """
    Create a deterministic mapping between
    class names and integer labels.
    """

    class_names = sorted(
        train_df["label"].unique()
    )

    class_to_index = {
        class_name: index
        for index, class_name
        in enumerate(class_names)
    }

    return (
        class_names,
        class_to_index,
    )


# =========================================
# Encode Labels
# =========================================

def encode_labels(
    dataframe,
    class_to_index,
):
    """
    Convert string labels to integer labels.
    """

    dataframe = dataframe.copy()

    dataframe["label_index"] = (
        dataframe["label"]
        .map(class_to_index)
    )

    if dataframe["label_index"].isna().any():

        raise ValueError(
            "Unknown class label detected."
        )

    dataframe["label_index"] = (
        dataframe["label_index"]
        .astype("int32")
    )

    return dataframe


# =========================================
# Load and Preprocess Image
# =========================================

def load_image(
    filepath,
    label,
):
    """
    Read a JPG image, convert it to RGB,
    and resize it to 224 x 224 while
    preserving aspect ratio using padding.

    Pixel values remain in the 0-255 range.
    Model-specific normalization will be
    handled later.
    """

    image_bytes = tf.io.read_file(
        filepath
    )

    image = tf.io.decode_jpeg(
        image_bytes,
        channels=3
    )

    image = tf.image.convert_image_dtype(
        image,
        tf.float32
    )

    # convert_image_dtype scales uint8
    # pixels to the 0-1 range, so restore
    # them to 0-255 to keep this loader
    # architecture-neutral.
    image = image * 255.0

    image = tf.image.resize_with_pad(
        image,
        target_height=IMAGE_SIZE[0],
        target_width=IMAGE_SIZE[1],
        method="bilinear",
    )

    image.set_shape(
        (
            IMAGE_SIZE[0],
            IMAGE_SIZE[1],
            3,
        )
    )

    return image, label


# =========================================
# Create TensorFlow Dataset
# =========================================

def create_tf_dataset(
    dataframe,
    training=False,
):
    """
    Convert a dataframe into an optimized
    tf.data.Dataset.
    """

    filepaths = dataframe[
        "filepath"
    ].astype(str).values

    labels = dataframe[
        "label_index"
    ].values

    dataset = (
        tf.data.Dataset
        .from_tensor_slices(
            (
                filepaths,
                labels,
            )
        )
    )

    if training:

        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=RANDOM_SEED,
            reshuffle_each_iteration=True,
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=NUM_PARALLEL_CALLS,
    )

    dataset = dataset.batch(
        BATCH_SIZE
    )

    dataset = dataset.prefetch(
        PREFETCH_BUFFER_SIZE
    )

    return dataset


# =========================================
# Build All Datasets
# =========================================

def load_datasets():
    """
    Build train, validation, and test
    TensorFlow datasets.
    """

    (
        train_df,
        validation_df,
        test_df,
    ) = load_split_manifests()

    (
        class_names,
        class_to_index,
    ) = build_class_mapping(
        train_df
    )

    train_df = encode_labels(
        train_df,
        class_to_index,
    )

    validation_df = encode_labels(
        validation_df,
        class_to_index,
    )

    test_df = encode_labels(
        test_df,
        class_to_index,
    )

    train_dataset = create_tf_dataset(
        train_df,
        training=True,
    )

    validation_dataset = create_tf_dataset(
        validation_df,
        training=False,
    )

    test_dataset = create_tf_dataset(
        test_df,
        training=False,
    )

    return (
        train_dataset,
        validation_dataset,
        test_dataset,
        class_names,
    )


# =========================================
# Validate Pipeline
# =========================================

def validate_pipeline(
    train_dataset,
    validation_dataset,
    test_dataset,
    class_names,
):
    """
    Validate dataset shapes, dtypes,
    pixel ranges, labels, and batch counts.
    """

    print("=" * 70)
    print("RECYCLEVISION TENSORFLOW DATA PIPELINE")
    print("=" * 70)

    print(
        f"\nNumber of Classes : "
        f"{len(class_names)}"
    )

    print("\nClass Mapping:")

    for index, class_name in enumerate(
        class_names
    ):

        print(
            f"{index:>2} -> "
            f"{class_name}"
        )

    print("\nDATASET BATCH COUNTS")
    print("-" * 70)

    train_batches = (
        tf.data.experimental.cardinality(
            train_dataset
        ).numpy()
    )

    validation_batches = (
        tf.data.experimental.cardinality(
            validation_dataset
        ).numpy()
    )

    test_batches = (
        tf.data.experimental.cardinality(
            test_dataset
        ).numpy()
    )

    print(
        f"Training Batches   : "
        f"{train_batches}"
    )

    print(
        f"Validation Batches : "
        f"{validation_batches}"
    )

    print(
        f"Test Batches       : "
        f"{test_batches}"
    )

    print("\nSAMPLE TRAINING BATCH")
    print("-" * 70)

    for images, labels in (
        train_dataset.take(1)
    ):

        print(
            f"Image Batch Shape  : "
            f"{images.shape}"
        )

        print(
            f"Label Batch Shape  : "
            f"{labels.shape}"
        )

        print(
            f"Image Data Type    : "
            f"{images.dtype}"
        )

        print(
            f"Label Data Type    : "
            f"{labels.dtype}"
        )

        print(
            f"Minimum Pixel Value: "
            f"{tf.reduce_min(images).numpy():.2f}"
        )

        print(
            f"Maximum Pixel Value: "
            f"{tf.reduce_max(images).numpy():.2f}"
        )

        print(
            f"Minimum Label      : "
            f"{tf.reduce_min(labels).numpy()}"
        )

        print(
            f"Maximum Label      : "
            f"{tf.reduce_max(labels).numpy()}"
        )

    print("\nEXPECTED IMAGE SHAPE")
    print("-" * 70)

    print(
        "Each image should be: "
        "(224, 224, 3)"
    )

    print("\n" + "=" * 70)
    print("DATA PIPELINE VALIDATION COMPLETE")
    print("=" * 70)


# =========================================
# Main
# =========================================

def main():

    (
        train_dataset,
        validation_dataset,
        test_dataset,
        class_names,
    ) = load_datasets()

    validate_pipeline(
        train_dataset,
        validation_dataset,
        test_dataset,
        class_names,
    )


if __name__ == "__main__":
    main()