"""
=========================================
Module Name : class_weights.py

Purpose:
Calculate class weights from the training
split to address class imbalance in the
RecycleVision classification models.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import (
    compute_class_weight,
)


# =========================================
# Configuration
# =========================================

TRAIN_CSV = Path(
    "data/processed/train_split.csv"
)

OUTPUT_PATH = Path(
    "data/processed/class_weights.csv"
)


# =========================================
# Load Training Split
# =========================================

def load_training_data():
    """
    Load the training split manifest.
    """

    if not TRAIN_CSV.exists():

        raise FileNotFoundError(
            f"Training split not found: "
            f"{TRAIN_CSV.resolve()}"
        )

    train_df = pd.read_csv(
        TRAIN_CSV
    )

    required_columns = {
        "filepath",
        "label",
    }

    missing_columns = (
        required_columns
        - set(train_df.columns)
    )

    if missing_columns:

        raise ValueError(
            f"Missing required columns: "
            f"{missing_columns}"
        )

    if train_df.empty:

        raise ValueError(
            "Training split is empty."
        )

    return train_df


# =========================================
# Calculate Class Weights
# =========================================

def calculate_class_weights(
    train_df,
):
    """
    Calculate balanced class weights using:

        n_samples
        ----------------------------
        n_classes * class_frequency

    Minority classes receive weights > 1.
    Majority classes receive weights < 1.
    """

    class_names = np.array(
        sorted(
            train_df["label"].unique()
        )
    )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=class_names,
        y=train_df["label"],
    )

    class_to_index = {
        class_name: index
        for index, class_name
        in enumerate(class_names)
    }

    class_weights = {
        class_to_index[class_name]:
            float(weight)

        for class_name, weight
        in zip(
            class_names,
            weights,
        )
    }

    return (
        class_names,
        class_to_index,
        class_weights,
    )


# =========================================
# Build Weight Summary
# =========================================

def build_weight_summary(
    train_df,
    class_names,
    class_to_index,
    class_weights,
):
    """
    Build a dataframe containing class
    frequencies and calculated weights.
    """

    counts = (
        train_df["label"]
        .value_counts()
    )

    total_images = len(
        train_df
    )

    records = []

    for class_name in class_names:

        class_index = (
            class_to_index[
                class_name
            ]
        )

        count = int(
            counts[class_name]
        )

        percentage = (
            count / total_images
        ) * 100

        weight = (
            class_weights[
                class_index
            ]
        )

        records.append(
            {
                "class_index":
                    class_index,

                "class_name":
                    class_name,

                "training_images":
                    count,

                "training_percentage":
                    percentage,

                "class_weight":
                    weight,
            }
        )

    return pd.DataFrame(
        records
    )


# =========================================
# Validate Class Weights
# =========================================

def validate_class_weights(
    summary_df,
):
    """
    Validate expected relationships between
    class frequencies and weights.
    """

    if summary_df[
        "class_weight"
    ].isna().any():

        raise ValueError(
            "Missing class weight detected."
        )

    if (
        summary_df["class_weight"] <= 0
    ).any():

        raise ValueError(
            "Invalid class weight detected."
        )

    majority_row = (
        summary_df.loc[
            summary_df[
                "training_images"
            ].idxmax()
        ]
    )

    minority_row = (
        summary_df.loc[
            summary_df[
                "training_images"
            ].idxmin()
        ]
    )

    if (
        majority_row["class_weight"]
        >= minority_row["class_weight"]
    ):

        raise ValueError(
            "Class weight validation failed."
        )

    weighted_contributions = (
        summary_df["training_images"]
        * summary_df["class_weight"]
    )

    if not (
        weighted_contributions.max()
        - weighted_contributions.min()
        < 1e-6
    ):

        raise ValueError(
            "Balanced weight validation failed."
        )

    print("\n" + "=" * 70)
    print("CLASS WEIGHT VALIDATION")
    print("=" * 70)

    print(
        f"Majority Class          : "
        f"{majority_row['class_name']}"
    )

    print(
        f"Majority Class Weight   : "
        f"{majority_row['class_weight']:.4f}"
    )

    print(
        f"Minority Class          : "
        f"{minority_row['class_name']}"
    )

    print(
        f"Minority Class Weight   : "
        f"{minority_row['class_weight']:.4f}"
    )

    print(
        "All weights positive     : True"
    )

    print(
        "Minority > majority weight: True"
    )

    print(
        "Balanced contribution     : True"
    )


# =========================================
# Display Summary
# =========================================

def display_summary(
    train_df,
    summary_df,
):
    """
    Display calculated class weights.
    """

    print("=" * 70)
    print("RECYCLEVISION CLASS WEIGHT CALCULATION")
    print("=" * 70)

    print(
        f"\nTraining Images : "
        f"{len(train_df)}"
    )

    print(
        f"Total Classes   : "
        f"{len(summary_df)}"
    )

    print(
        "\nCLASS WEIGHTS"
    )

    print(
        "-" * 70
    )

    display_df = (
        summary_df.copy()
    )

    display_df[
        "training_percentage"
    ] = display_df[
        "training_percentage"
    ].map(
        lambda value:
        f"{value:.2f}%"
    )

    display_df[
        "class_weight"
    ] = display_df[
        "class_weight"
    ].map(
        lambda value:
        f"{value:.4f}"
    )

    print(
        display_df.to_string(
            index=False
        )
    )


# =========================================
# Save Weights
# =========================================

def save_weights(
    summary_df,
):
    """
    Save calculated class weights for
    documentation and later inspection.
    """

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print(
        f"\nClass weights saved to: "
        f"{OUTPUT_PATH}"
    )


# =========================================
# Public Helper for Model Training
# =========================================

def get_class_weights():
    """
    Return class weights as a dictionary
    suitable for Keras model.fit().

    Example:

        {
            0: 0.0,
            1: 0.0,
            ...
        }
    """

    train_df = (
        load_training_data()
    )

    (
        _,
        _,
        class_weights,
    ) = calculate_class_weights(
        train_df
    )

    return class_weights


# =========================================
# Main
# =========================================

def main():

    train_df = (
        load_training_data()
    )

    (
        class_names,
        class_to_index,
        class_weights,
    ) = calculate_class_weights(
        train_df
    )

    summary_df = (
        build_weight_summary(
            train_df,
            class_names,
            class_to_index,
            class_weights,
        )
    )

    display_summary(
        train_df,
        summary_df,
    )

    validate_class_weights(
        summary_df
    )

    save_weights(
        summary_df
    )

    print("\n" + "=" * 70)
    print("CLASS WEIGHT CALCULATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()