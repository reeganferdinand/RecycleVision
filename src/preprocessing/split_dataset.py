"""
=========================================
Module Name : split_dataset.py

Purpose:
Create reproducible stratified train,
validation, and test splits for the
RecycleVision image dataset.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# =========================================
# Configuration
# =========================================

DATASET_PATH = Path(
    "data/raw/garbage_classification"
)

OUTPUT_PATH = Path(
    "data/processed"
)

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

RANDOM_STATE = 42

TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15


# =========================================
# Build Dataset Index
# =========================================

def build_dataset_index():
    """
    Build a dataframe containing the path
    and class label of every valid image.
    """

    records = []

    class_folders = sorted(
        folder
        for folder in DATASET_PATH.iterdir()
        if folder.is_dir()
    )

    for class_folder in class_folders:

        image_files = sorted(
            file
            for file in class_folder.iterdir()
            if file.is_file()
            and file.suffix.lower()
            in VALID_EXTENSIONS
        )

        for image_path in image_files:

            records.append(
                {
                    "filepath": str(image_path),
                    "label": class_folder.name,
                }
            )

    dataset = pd.DataFrame(records)

    return dataset


# =========================================
# Split Dataset
# =========================================

def create_splits(dataset):
    """
    Create stratified train, validation,
    and test splits.

    First:
        70% train
        30% temporary

    Then temporary data is divided equally:
        15% validation
        15% test
    """

    train_df, temp_df = train_test_split(
        dataset,
        test_size=(
            VALIDATION_SIZE + TEST_SIZE
        ),
        random_state=RANDOM_STATE,
        stratify=dataset["label"],
    )

    validation_ratio = (
        TEST_SIZE
        / (VALIDATION_SIZE + TEST_SIZE)
    )

    validation_df, test_df = (
        train_test_split(
            temp_df,
            test_size=validation_ratio,
            random_state=RANDOM_STATE,
            stratify=temp_df["label"],
        )
    )

    return (
        train_df,
        validation_df,
        test_df,
    )


# =========================================
# Validate Splits
# =========================================

def validate_splits(
    dataset,
    train_df,
    validation_df,
    test_df,
):
    """
    Validate split sizes, duplicates,
    class coverage, and data leakage.
    """

    original_paths = set(
        dataset["filepath"]
    )

    train_paths = set(
        train_df["filepath"]
    )

    validation_paths = set(
        validation_df["filepath"]
    )

    test_paths = set(
        test_df["filepath"]
    )

    print("\n" + "=" * 70)
    print("SPLIT VALIDATION")
    print("=" * 70)

    # -------------------------------------
    # Coverage
    # -------------------------------------

    combined_paths = (
        train_paths
        | validation_paths
        | test_paths
    )

    coverage_valid = (
        combined_paths == original_paths
    )

    print(
        f"All images accounted for     : "
        f"{coverage_valid}"
    )

    # -------------------------------------
    # Leakage
    # -------------------------------------

    train_validation_overlap = (
        train_paths & validation_paths
    )

    train_test_overlap = (
        train_paths & test_paths
    )

    validation_test_overlap = (
        validation_paths & test_paths
    )

    leakage_detected = any(
        [
            train_validation_overlap,
            train_test_overlap,
            validation_test_overlap,
        ]
    )

    print(
        f"Data leakage detected        : "
        f"{leakage_detected}"
    )

    # -------------------------------------
    # Duplicate paths
    # -------------------------------------

    duplicate_paths = (
        dataset["filepath"]
        .duplicated()
        .sum()
    )

    print(
        f"Duplicate file paths         : "
        f"{duplicate_paths}"
    )

    # -------------------------------------
    # Class coverage
    # -------------------------------------

    expected_classes = set(
        dataset["label"].unique()
    )

    train_classes = set(
        train_df["label"].unique()
    )

    validation_classes = set(
        validation_df["label"].unique()
    )

    test_classes = set(
        test_df["label"].unique()
    )

    print(
        f"All classes in training      : "
        f"{train_classes == expected_classes}"
    )

    print(
        f"All classes in validation    : "
        f"{validation_classes == expected_classes}"
    )

    print(
        f"All classes in test          : "
        f"{test_classes == expected_classes}"
    )

    if not coverage_valid:
        raise ValueError(
            "Split validation failed: "
            "not all images are accounted for."
        )

    if leakage_detected:
        raise ValueError(
            "Split validation failed: "
            "data leakage detected."
        )

    if duplicate_paths != 0:
        raise ValueError(
            "Split validation failed: "
            "duplicate file paths detected."
        )

    if not (
        train_classes
        == validation_classes
        == test_classes
        == expected_classes
    ):
        raise ValueError(
            "Split validation failed: "
            "class coverage is incomplete."
        )


# =========================================
# Display Split Summary
# =========================================

def display_split_summary(
    dataset,
    train_df,
    validation_df,
    test_df,
):
    """
    Display dataset split sizes and
    per-class distribution.
    """

    total_images = len(dataset)

    print("=" * 70)
    print("RECYCLEVISION DATASET SPLITTING")
    print("=" * 70)

    print(
        f"\nTotal Images       : "
        f"{total_images}"
    )

    print(
        f"Training Images    : "
        f"{len(train_df)} "
        f"({len(train_df) / total_images * 100:.2f}%)"
    )

    print(
        f"Validation Images  : "
        f"{len(validation_df)} "
        f"({len(validation_df) / total_images * 100:.2f}%)"
    )

    print(
        f"Test Images        : "
        f"{len(test_df)} "
        f"({len(test_df) / total_images * 100:.2f}%)"
    )

    print("\nPER-CLASS SPLIT DISTRIBUTION")
    print("-" * 70)

    summary = pd.DataFrame(
        {
            "Total": (
                dataset["label"]
                .value_counts()
            ),
            "Train": (
                train_df["label"]
                .value_counts()
            ),
            "Validation": (
                validation_df["label"]
                .value_counts()
            ),
            "Test": (
                test_df["label"]
                .value_counts()
            ),
        }
    )

    summary = summary.sort_index()

    print(summary.to_string())


# =========================================
# Save Split Files
# =========================================

def save_splits(
    train_df,
    validation_df,
    test_df,
):
    """
    Save dataset split manifests as CSV.
    """

    OUTPUT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    train_df = (
        train_df
        .sort_values(
            ["label", "filepath"]
        )
        .reset_index(drop=True)
    )

    validation_df = (
        validation_df
        .sort_values(
            ["label", "filepath"]
        )
        .reset_index(drop=True)
    )

    test_df = (
        test_df
        .sort_values(
            ["label", "filepath"]
        )
        .reset_index(drop=True)
    )

    train_path = (
        OUTPUT_PATH
        / "train_split.csv"
    )

    validation_path = (
        OUTPUT_PATH
        / "validation_split.csv"
    )

    test_path = (
        OUTPUT_PATH
        / "test_split.csv"
    )

    train_df.to_csv(
        train_path,
        index=False
    )

    validation_df.to_csv(
        validation_path,
        index=False
    )

    test_df.to_csv(
        test_path,
        index=False
    )

    print("\nSplit files saved:")

    print(
        f" - {train_path}"
    )

    print(
        f" - {validation_path}"
    )

    print(
        f" - {test_path}"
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

    dataset = build_dataset_index()

    if dataset.empty:

        raise ValueError(
            "No valid images found."
        )

    (
        train_df,
        validation_df,
        test_df,
    ) = create_splits(dataset)

    display_split_summary(
        dataset,
        train_df,
        validation_df,
        test_df,
    )

    validate_splits(
        dataset,
        train_df,
        validation_df,
        test_df,
    )

    save_splits(
        train_df,
        validation_df,
        test_df,
    )

    print("\n" + "=" * 70)
    print("DATASET SPLITTING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()