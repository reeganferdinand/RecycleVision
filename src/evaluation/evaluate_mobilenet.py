"""
=========================================
Module Name : evaluate_mobilenet.py

Purpose:
Evaluate the trained RecycleVision
MobileNetV2 transfer learning model on
the untouched test dataset.

Generates:
- Test loss and accuracy
- Classification report
- Confusion matrix
- Per-class F1-score chart
- Individual test predictions
- Evaluation summary

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)

from src.preprocessing.data_loader import (
    load_datasets,
)


# =========================================
# Configuration
# =========================================

MODEL_PATH = Path(
    "saved_models/mobilenet_best.keras"
)

CLASS_NAMES_PATH = Path(
    "saved_models/class_names.json"
)

REPORT_DIR = Path("reports")
FIGURE_DIR = REPORT_DIR / "figures"
METRICS_DIR = REPORT_DIR / "metrics"

CLASSIFICATION_REPORT_PATH = (
    METRICS_DIR
    / "mobilenet_classification_report.csv"
)

CONFUSION_MATRIX_CSV_PATH = (
    METRICS_DIR
    / "mobilenet_confusion_matrix.csv"
)

PREDICTIONS_PATH = (
    METRICS_DIR
    / "mobilenet_test_predictions.csv"
)

SUMMARY_PATH = (
    METRICS_DIR
    / "mobilenet_test_summary.txt"
)

CONFUSION_MATRIX_FIGURE_PATH = (
    FIGURE_DIR
    / "mobilenet_confusion_matrix.png"
)

PER_CLASS_F1_FIGURE_PATH = (
    FIGURE_DIR
    / "mobilenet_per_class_f1.png"
)


# =========================================
# Create Output Directories
# =========================================

def create_output_directories():

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


# =========================================
# Load Class Names
# =========================================

def load_class_names():

    if not CLASS_NAMES_PATH.exists():

        raise FileNotFoundError(
            f"Class names file not found: "
            f"{CLASS_NAMES_PATH.resolve()}"
        )

    with open(
        CLASS_NAMES_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        class_names = json.load(file)

    return class_names


# =========================================
# Load Trained Model
# =========================================

def load_trained_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: "
            f"{MODEL_PATH.resolve()}"
        )

    print(
        f"\nLoading model:\n"
        f"{MODEL_PATH}"
    )

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print(
        "Model loaded successfully."
    )

    return model


# =========================================
# Collect True Labels
# =========================================

def collect_true_labels(
    test_dataset,
):

    true_labels = []

    for _, labels in test_dataset:

        true_labels.extend(
            labels.numpy()
        )

    return np.array(
        true_labels,
        dtype=np.int32,
    )


# =========================================
# Generate Predictions
# =========================================

def generate_predictions(
    model,
    test_dataset,
):

    print(
        "\nGenerating predictions..."
    )

    probabilities = model.predict(
        test_dataset,
        verbose=1,
    )

    predicted_labels = np.argmax(
        probabilities,
        axis=1,
    )

    confidence_scores = np.max(
        probabilities,
        axis=1,
    )

    return (
        probabilities,
        predicted_labels,
        confidence_scores,
    )


# =========================================
# Save Classification Report
# =========================================

def save_classification_report(
    true_labels,
    predicted_labels,
    class_names,
):

    labels = list(
        range(len(class_names))
    )

    report = classification_report(
        true_labels,
        predicted_labels,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    report_df = (
        pd.DataFrame(report)
        .transpose()
    )

    report_df.to_csv(
        CLASSIFICATION_REPORT_PATH
    )

    print(
        "\nCLASSIFICATION REPORT"
    )

    print("-" * 70)

    print(
        classification_report(
            true_labels,
            predicted_labels,
            labels=labels,
            target_names=class_names,
            zero_division=0,
            digits=4,
        )
    )

    print(
        "Classification report saved to:"
    )

    print(
        CLASSIFICATION_REPORT_PATH
    )

    return report_df


# =========================================
# Save Confusion Matrix
# =========================================

def save_confusion_matrix(
    true_labels,
    predicted_labels,
    class_names,
):

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=list(
            range(len(class_names))
        ),
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names,
    )

    matrix_df.to_csv(
        CONFUSION_MATRIX_CSV_PATH
    )

    print(
        "\nConfusion matrix CSV saved to:"
    )

    print(
        CONFUSION_MATRIX_CSV_PATH
    )

    return matrix


# =========================================
# Plot Confusion Matrix
# =========================================

def plot_confusion_matrix(
    matrix,
    class_names,
):

    figure, axis = plt.subplots(
        figsize=(12, 10)
    )

    image = axis.imshow(
        matrix,
        interpolation="nearest",
        cmap="Blues",
    )

    figure.colorbar(
        image,
        ax=axis,
    )

    axis.set(
        xticks=np.arange(
            len(class_names)
        ),
        yticks=np.arange(
            len(class_names)
        ),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted Class",
        ylabel="True Class",
        title=(
            "RecycleVision MobileNetV2 "
            "- Confusion Matrix"
        ),
    )

    plt.setp(
        axis.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )

    threshold = (
        matrix.max() / 2.0
        if matrix.size
        else 0
    )

    for row in range(
        matrix.shape[0]
    ):

        for column in range(
            matrix.shape[1]
        ):

            value = matrix[
                row,
                column,
            ]

            axis.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > threshold
                    else "black"
                ),
                fontsize=8,
            )

    figure.tight_layout()

    figure.savefig(
        CONFUSION_MATRIX_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    print(
        "Confusion matrix figure "
        "saved to:"
    )

    print(
        CONFUSION_MATRIX_FIGURE_PATH
    )


# =========================================
# Plot Per-Class F1 Scores
# =========================================

def plot_per_class_f1(
    report_df,
    class_names,
):

    f1_scores = [
        report_df.loc[
            class_name,
            "f1-score",
        ]
        for class_name
        in class_names
    ]

    figure, axis = plt.subplots(
        figsize=(12, 7)
    )

    bars = axis.bar(
        class_names,
        f1_scores,
    )

    axis.set_title(
        "RecycleVision MobileNetV2 "
        "- Per-Class F1 Score"
    )

    axis.set_xlabel(
        "Garbage Class"
    )

    axis.set_ylabel(
        "F1 Score"
    )

    axis.set_ylim(
        0,
        1,
    )

    axis.tick_params(
        axis="x",
        rotation=45,
    )

    for bar, score in zip(
        bars,
        f1_scores,
    ):

        axis.text(
            bar.get_x()
            + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{score:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    figure.tight_layout()

    figure.savefig(
        PER_CLASS_F1_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    print(
        "Per-class F1 figure saved to:"
    )

    print(
        PER_CLASS_F1_FIGURE_PATH
    )


# =========================================
# Save Test Predictions
# =========================================

def save_predictions(
    true_labels,
    predicted_labels,
    confidence_scores,
    class_names,
):

    prediction_df = pd.DataFrame(
        {
            "true_index":
                true_labels,

            "true_class":
                [
                    class_names[index]
                    for index
                    in true_labels
                ],

            "predicted_index":
                predicted_labels,

            "predicted_class":
                [
                    class_names[index]
                    for index
                    in predicted_labels
                ],

            "confidence":
                confidence_scores,

            "correct":
                (
                    true_labels
                    == predicted_labels
                ),
        }
    )

    prediction_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    print(
        "\nTest predictions saved to:"
    )

    print(
        PREDICTIONS_PATH
    )

    return prediction_df


# =========================================
# Save Evaluation Summary
# =========================================

def save_evaluation_summary(
    test_loss,
    test_accuracy,
    report_df,
    prediction_df,
):

    macro_precision = (
        report_df.loc[
            "macro avg",
            "precision",
        ]
    )

    macro_recall = (
        report_df.loc[
            "macro avg",
            "recall",
        ]
    )

    macro_f1 = (
        report_df.loc[
            "macro avg",
            "f1-score",
        ]
    )

    weighted_precision = (
        report_df.loc[
            "weighted avg",
            "precision",
        ]
    )

    weighted_recall = (
        report_df.loc[
            "weighted avg",
            "recall",
        ]
    )

    weighted_f1 = (
        report_df.loc[
            "weighted avg",
            "f1-score",
        ]
    )

    total_predictions = len(
        prediction_df
    )

    correct_predictions = int(
        prediction_df["correct"].sum()
    )

    incorrect_predictions = (
        total_predictions
        - correct_predictions
    )

    summary = f"""
======================================================================
RECYCLEVISION MOBILENETV2 TEST EVALUATION
======================================================================

MODEL
----------------------------------------------------------------------
Model                       : {MODEL_PATH}

TEST DATASET
----------------------------------------------------------------------
Total Test Images           : {total_predictions}
Correct Predictions         : {correct_predictions}
Incorrect Predictions       : {incorrect_predictions}

OVERALL PERFORMANCE
----------------------------------------------------------------------
Test Loss                   : {test_loss:.4f}
Test Accuracy               : {test_accuracy:.4f}
Test Accuracy (%)           : {test_accuracy * 100:.2f}%

MACRO AVERAGE
----------------------------------------------------------------------
Macro Precision             : {macro_precision:.4f}
Macro Recall                : {macro_recall:.4f}
Macro F1 Score              : {macro_f1:.4f}

WEIGHTED AVERAGE
----------------------------------------------------------------------
Weighted Precision          : {weighted_precision:.4f}
Weighted Recall             : {weighted_recall:.4f}
Weighted F1 Score           : {weighted_f1:.4f}

======================================================================
MOBILENETV2 TEST EVALUATION COMPLETE
======================================================================
"""

    SUMMARY_PATH.write_text(
        summary.strip(),
        encoding="utf-8",
    )

    print(
        "\n" + summary
    )

    print(
        f"Evaluation summary saved to: "
        f"{SUMMARY_PATH}"
    )


# =========================================
# Main
# =========================================

def main():

    print("=" * 70)

    print(
        "RECYCLEVISION MOBILENETV2 "
        "TEST EVALUATION"
    )

    print("=" * 70)

    create_output_directories()

    # -------------------------------------
    # Load Test Dataset
    # -------------------------------------

    print(
        "\nLoading test dataset..."
    )

    (
        _,
        _,
        test_dataset,
        dataset_class_names,
    ) = load_datasets()

    # -------------------------------------
    # Load Saved Class Mapping
    # -------------------------------------

    class_names = (
        load_class_names()
    )

    if (
        list(class_names)
        != list(dataset_class_names)
    ):

        raise ValueError(
            "Saved class names do not "
            "match dataset class mapping."
        )

    print(
        f"Test classes: "
        f"{len(class_names)}"
    )

    # -------------------------------------
    # Load Best MobileNetV2
    # -------------------------------------

    model = (
        load_trained_model()
    )

    # -------------------------------------
    # Evaluate
    # -------------------------------------

    print(
        "\nEvaluating MobileNetV2 on "
        "untouched test dataset..."
    )

    test_loss, test_accuracy = (
        model.evaluate(
            test_dataset,
            verbose=1,
        )
    )

    print(
        f"\nTest Loss     : "
        f"{test_loss:.4f}"
    )

    print(
        f"Test Accuracy : "
        f"{test_accuracy:.4f}"
    )

    print(
        f"Test Accuracy : "
        f"{test_accuracy * 100:.2f}%"
    )

    # -------------------------------------
    # True Labels
    # -------------------------------------

    true_labels = (
        collect_true_labels(
            test_dataset
        )
    )

    # -------------------------------------
    # Predictions
    # -------------------------------------

    (
        _,
        predicted_labels,
        confidence_scores,
    ) = generate_predictions(
        model,
        test_dataset,
    )

    if (
        len(true_labels)
        != len(predicted_labels)
    ):

        raise ValueError(
            "True label and prediction "
            "counts do not match."
        )

    # -------------------------------------
    # Classification Report
    # -------------------------------------

    report_df = (
        save_classification_report(
            true_labels,
            predicted_labels,
            class_names,
        )
    )

    # -------------------------------------
    # Confusion Matrix
    # -------------------------------------

    matrix = (
        save_confusion_matrix(
            true_labels,
            predicted_labels,
            class_names,
        )
    )

    plot_confusion_matrix(
        matrix,
        class_names,
    )

    # -------------------------------------
    # Per-Class F1
    # -------------------------------------

    plot_per_class_f1(
        report_df,
        class_names,
    )

    # -------------------------------------
    # Predictions
    # -------------------------------------

    prediction_df = (
        save_predictions(
            true_labels,
            predicted_labels,
            confidence_scores,
            class_names,
        )
    )

    # -------------------------------------
    # Evaluation Summary
    # -------------------------------------

    save_evaluation_summary(
        test_loss,
        test_accuracy,
        report_df,
        prediction_df,
    )


if __name__ == "__main__":
    main()