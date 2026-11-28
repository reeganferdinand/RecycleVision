"""
=========================================
Module Name : folder_evaluation.py

Purpose:
Generate evaluation reports for
folder-based image predictions.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from pathlib import Path
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix

import pandas as pd


# =========================================
# Configuration
# =========================================

OUTPUT_DIR = Path(
    "reports/predictions"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

# =========================================
# Save Folder Predictions
# =========================================

def save_folder_predictions(
    dataframe,
):
    """
    Save complete prediction results.
    """

    output_path = (
        OUTPUT_DIR
        / "folder_predictions.csv"
    )

    dataframe.to_csv(
        output_path,
        index=False,
    )

    print(
        f"\nFolder Predictions:\n"
        f"{output_path}"
    )

    return output_path


# =========================================
# Save Misclassified Images
# =========================================

def save_misclassified_images(
    dataframe,
):
    """
    Save only incorrect predictions.
    """

    misclassified = dataframe[
        dataframe["Correct"] == False
    ]

    output_path = (
        OUTPUT_DIR
        / "misclassified_images.csv"
    )

    misclassified.to_csv(
        output_path,
        index=False,
    )

    print(
        f"\nMisclassified Images:\n"
        f"{output_path}"
    )

    return output_path

# =========================================
# Save Low Confidence Predictions
# =========================================

def save_low_confidence_predictions(
    dataframe,
    threshold=70,
):
    """
    Save predictions having confidence
    below the given threshold.
    """

    low_confidence = dataframe[
        dataframe["Confidence (%)"] < threshold
    ]

    output_path = (
        OUTPUT_DIR
        / "low_confidence_predictions.csv"
    )

    low_confidence.to_csv(
        output_path,
        index=False,
    )

    print(
        f"\nLow Confidence Predictions:\n"
        f"{output_path}"
    )

    return output_path

# =========================================
# Save Confidence Summary
# =========================================

def save_confidence_summary(
    dataframe,
):
    """
    Generate confidence distribution
    summary.
    """

    bins = [
        0,
        50,
        60,
        70,
        80,
        90,
        100,
    ]

    labels = [
        "0-50%",
        "50-60%",
        "60-70%",
        "70-80%",
        "80-90%",
        "90-100%",
    ]

    summary = (
        dataframe
        .copy()
    )

    summary["Confidence Range"] = pd.cut(

        summary["Confidence (%)"],

        bins=bins,

        labels=labels,

        include_lowest=True,

    )

    confidence_summary = (

        summary

        .groupby(
            "Confidence Range",
            observed=False,
        )

        .size()

        .reset_index(
            name="Images"
        )

    )

    confidence_summary[
        "Percentage (%)"
    ] = (

        confidence_summary["Images"]

        / len(summary)

        * 100

    ).round(2)

    output_path = (

        OUTPUT_DIR

        / "confidence_summary.csv"

    )

    confidence_summary.to_csv(

        output_path,

        index=False,

    )

    print(

        f"\nConfidence Summary:\n"

        f"{output_path}"

    )

    return output_path

# =========================================
# Save Per-Class Accuracy
# =========================================

def save_per_class_accuracy(
    dataframe,
):
    """
    Generate per-class accuracy report.
    """

    per_class_results = []

    class_names = sorted(
        dataframe["Actual Class"].unique()
    )

    for class_name in class_names:

        class_dataframe = dataframe[
            dataframe["Actual Class"] == class_name
        ]

        total_images = len(
            class_dataframe
        )

        correct_predictions = (
            class_dataframe["Correct"]
            .sum()
        )

        accuracy = (
            correct_predictions
            / total_images
        ) * 100

        per_class_results.append(

            {

                "Class": class_name,

                "Total Images": total_images,

                "Correct Predictions": correct_predictions,

                "Incorrect Predictions":
                    total_images
                    - correct_predictions,

                "Accuracy (%)": round(
                    accuracy,
                    2,
                ),

            }

        )

    per_class_dataframe = pd.DataFrame(
        per_class_results
    )

    output_path = (
        OUTPUT_DIR
        / "per_class_accuracy.csv"
    )

    per_class_dataframe.to_csv(
        output_path,
        index=False,
    )

    print(
        f"\nPer-Class Accuracy:\n"
        f"{output_path}"
    )

    return output_path

# =========================================
# Save Confusion Matrix
# =========================================

def save_confusion_matrix(
    dataframe,
):
    """
    Generate and save the confusion
    matrix figure.
    """

    class_names = sorted(
        dataframe["Actual Class"].unique()
    )

    matrix = confusion_matrix(

        dataframe["Actual Class"],

        dataframe["Predicted Class"],

        labels=class_names,

    )

    plt.figure(
        figsize=(10, 8)
    )

    plt.imshow(
        matrix,
        interpolation="nearest",
    )

    plt.title(
        "RecycleVision Folder Confusion Matrix"
    )

    plt.colorbar()

    tick_marks = range(
        len(class_names)
    )

    plt.xticks(
        tick_marks,
        class_names,
        rotation=45,
        ha="right",
    )

    plt.yticks(
        tick_marks,
        class_names,
    )

    plt.xlabel(
        "Predicted Class"
    )

    plt.ylabel(
        "Actual Class"
    )

    for row in range(
        matrix.shape[0]
    ):

        for column in range(
            matrix.shape[1]
        ):

            plt.text(

                column,

                row,

                str(
                    matrix[row, column]
                ),

                ha="center",

                va="center",

                fontsize=8,

            )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "folder_confusion_matrix.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"\nConfusion Matrix:\n"
        f"{output_path}"
    )

    return output_path

# =========================================
# Print Evaluation Summary
# =========================================

def print_evaluation_summary(
    dataframe,
    prediction_csv,
    misclassified_csv,
    low_confidence_csv,
    confidence_summary_csv,
    per_class_csv,
):
    """
    Print folder prediction summary.
    """

    total_images = len(
        dataframe
    )

    correct_predictions = int(
        dataframe["Correct"].sum()
    )

    incorrect_predictions = (
        total_images
        - correct_predictions
    )

    accuracy = (
        correct_predictions
        / total_images
    ) * 100

    print("\n" + "=" * 70)
    print("RECYCLEVISION FOLDER EVALUATION SUMMARY")
    print("=" * 70)

    print()

    print(
        f"Images Processed      : {total_images}"
    )

    print(
        f"Correct Predictions   : {correct_predictions}"
    )

    print(
        f"Incorrect Predictions : {incorrect_predictions}"
    )

    print(
        f"Overall Accuracy      : "
        f"{accuracy:.2f}%"
    )

    print()

    print(
        f"Folder Predictions    :\n"
        f"{prediction_csv}"
    )

    print()

    print(
        f"Misclassified Images  :\n"
        f"{misclassified_csv}"
    )

    print()

    print(
        f"Low Confidence Images :\n"
        f"{low_confidence_csv}"
    )

    print()

    print(
        f"Confidence Summary    :\n"
        f"{confidence_summary_csv}"
    )

    print()

    print(
        f"Per-Class Accuracy    :\n"
        f"{per_class_csv}"
    )

    print("\n" + "=" * 70)

# =========================================
# Validate Prediction DataFrame
# =========================================

def validate_prediction_dataframe(
    dataframe,
):
    """
    Validate the prediction dataframe
    before generating reports.
    """

    print("=" * 70)
    print("RECYCLEVISION FOLDER EVALUATION VALIDATION")
    print("=" * 70)

    required_columns = [

        "Image",

        "Actual Class",

        "Predicted Class",

        "Confidence (%)",

        "Correct",

    ]

    missing_columns = []

    for column in required_columns:

        if column not in dataframe.columns:

            missing_columns.append(
                column
            )

    if len(missing_columns) == 0:

        print("\nValidation Status : PASSED")

    else:

        print("\nValidation Status : FAILED")

        print("\nMissing Columns:")

        for column in missing_columns:

            print(
                f"- {column}"
            )

    print()

    print(
        f"Total Predictions : {len(dataframe)}"
    )

    print(
        f"Columns Available : {len(dataframe.columns)}"
    )

    print("\nColumns")

    for column in dataframe.columns:

        print(
            f"✓ {column}"
        )

    print("\n" + "=" * 70)


# =========================================
# Main (Validation)
# =========================================

def main():

    print("=" * 70)
    print("RECYCLEVISION FOLDER EVALUATION")
    print("=" * 70)

    print()

    print(
        "This module is intended to be "
        "used by predict_folder.py"
    )

    print()

    print(
        "Available Functions"
    )

    print("-" * 70)

    print(
        "✓ save_folder_predictions()"
    )

    print(
        "✓ save_misclassified_images()"
    )

    print(
        "✓ save_per_class_accuracy()"
    )

    print(
        "✓ print_evaluation_summary()"
    )

    print(
        "✓ validate_prediction_dataframe()"
    )

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()