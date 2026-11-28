"""
=========================================
Module Name : efficientnet_finetuned_best.py

Purpose:
Evaluate the best fine-tuned RecycleVision
EfficientNetB0 transfer-learning model
on the untouched test dataset.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.preprocessing.data_loader import (
    load_datasets,
)


# =========================================
# Configuration
# =========================================

MODEL_PATH = Path(
    "saved_models/efficientnet_finetuned_best.keras"
)

REPORT_DIR = Path("reports")
FIGURE_DIR = REPORT_DIR / "figures"
METRICS_DIR = REPORT_DIR / "metrics"

CLASSIFICATION_REPORT_PATH = (
    METRICS_DIR
    / "efficientnet_finetuned_classification_report.csv"
)

CONFUSION_MATRIX_CSV_PATH = (
    METRICS_DIR
    / "efficientnet_finetuned_confusion_matrix.csv"
)

CONFUSION_MATRIX_FIGURE_PATH = (
    FIGURE_DIR
    / "efficientnet_finetuned_confusion_matrix.png"
)

PER_CLASS_F1_PATH = (
    FIGURE_DIR
    / "efficientnet_finetuned_per_class_f1.png"
)

PREDICTIONS_PATH = (
    METRICS_DIR
    / "efficientnet_finetuned_test_predictions.csv"
)

SUMMARY_PATH = (
    METRICS_DIR
    / "efficientnet_finetuned_test_summary.txt"
)


# =========================================
# Create Output Directories
# =========================================

def create_output_directories():
    """
    Create report directories if they
    do not already exist.
    """

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


# =========================================
# Load Model
# =========================================

def load_trained_model():
    """
    Load the best EfficientNetB0 model.
    """

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: "
            f"{MODEL_PATH.resolve()}"
        )

    print("\nLoading model:")
    print(MODEL_PATH)

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print(
        "Model loaded successfully."
    )

    return model


# =========================================
# Generate Predictions
# =========================================

def generate_predictions(
    model,
    test_dataset,
):
    """
    Generate true labels, predicted labels,
    and prediction confidence scores.
    """

    print(
        "\nGenerating predictions..."
    )

    prediction_probabilities = (
        model.predict(
            test_dataset,
            verbose=1,
        )
    )

    predicted_labels = np.argmax(
        prediction_probabilities,
        axis=1,
    )

    true_labels = np.concatenate(
        [
            labels.numpy()
            for _, labels
            in test_dataset
        ]
    )

    confidence_scores = np.max(
        prediction_probabilities,
        axis=1,
    )

    return (
        true_labels,
        predicted_labels,
        confidence_scores,
        prediction_probabilities,
    )


# =========================================
# Classification Report
# =========================================

def save_classification_report(
    true_labels,
    predicted_labels,
    class_names,
):
    """
    Generate and save the classification
    report.
    """

    report_dict = classification_report(
        true_labels,
        predicted_labels,
        labels=range(len(class_names)),
        target_names=class_names,
        output_dict=True,
        digits=4,
        zero_division=0,
    )

    report_text = classification_report(
        true_labels,
        predicted_labels,
        labels=range(len(class_names)),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    print(
        "\nCLASSIFICATION REPORT"
    )

    print("-" * 70)

    print(report_text)

    report_df = pd.DataFrame(
        report_dict
    ).transpose()

    report_df.to_csv(
        CLASSIFICATION_REPORT_PATH
    )

    print(
        "\nClassification report "
        "saved to:"
    )

    print(
        CLASSIFICATION_REPORT_PATH
    )

    return report_dict


# =========================================
# Confusion Matrix
# =========================================

def save_confusion_matrix(
    true_labels,
    predicted_labels,
    class_names,
):
    """
    Generate and save confusion matrix
    as both CSV and image.
    """

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=range(len(class_names)),
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names,
    )

    matrix_df.index.name = "Actual"
    matrix_df.columns.name = "Predicted"

    matrix_df.to_csv(
        CONFUSION_MATRIX_CSV_PATH
    )

    print(
        "\nConfusion matrix CSV "
        "saved to:"
    )

    print(
        CONFUSION_MATRIX_CSV_PATH
    )

    # -------------------------------------
    # Plot
    # -------------------------------------

    fig, ax = plt.subplots(
        figsize=(12, 10)
    )

    image = ax.imshow(
        matrix,
        interpolation="nearest",
    )

    fig.colorbar(
        image,
        ax=ax,
    )

    ax.set(
        xticks=np.arange(
            len(class_names)
        ),
        yticks=np.arange(
            len(class_names)
        ),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Actual Class",
        xlabel="Predicted Class",
        title=(
            "RecycleVision Fine-Tuned EfficientNetB0 "
            "- Confusion Matrix"
        ),
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )

    threshold = (
        matrix.max() / 2.0
    )

    for row in range(
        matrix.shape[0]
    ):

        for column in range(
            matrix.shape[1]
        ):

            ax.text(
                column,
                row,
                str(
                    matrix[
                        row,
                        column,
                    ]
                ),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[
                        row,
                        column
                    ] > threshold
                    else "black"
                ),
                fontsize=8,
            )

    plt.tight_layout()

    plt.savefig(
        CONFUSION_MATRIX_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        "Confusion matrix figure "
        "saved to:"
    )

    print(
        CONFUSION_MATRIX_FIGURE_PATH
    )

    return matrix


# =========================================
# Per-Class F1 Plot
# =========================================

def save_per_class_f1(
    true_labels,
    predicted_labels,
    class_names,
):
    """
    Calculate and visualize per-class
    F1 scores.
    """

    (
        precision,
        recall,
        f1_scores,
        support,
    ) = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=range(len(class_names)),
        zero_division=0,
    )

    plt.figure(
        figsize=(12, 7)
    )

    plt.bar(
        class_names,
        f1_scores,
    )

    plt.title(
        "RecycleVision Fine-Tuned EfficientNetB0 "
        "- Per-Class F1 Score"
    )

    plt.xlabel(
        "Garbage Class"
    )

    plt.ylabel(
        "F1 Score"
    )

    plt.ylim(
        0,
        1,
    )

    plt.xticks(
        rotation=45,
        ha="right",
    )

    plt.grid(
        axis="y",
        alpha=0.3,
    )

    plt.tight_layout()

    plt.savefig(
        PER_CLASS_F1_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        "Per-class F1 figure "
        "saved to:"
    )

    print(
        PER_CLASS_F1_PATH
    )

    return (
        precision,
        recall,
        f1_scores,
        support,
    )


# =========================================
# Save Test Predictions
# =========================================

def save_test_predictions(
    true_labels,
    predicted_labels,
    confidence_scores,
    class_names,
):
    """
    Save image-level test predictions.
    """

    true_class_names = [
        class_names[index]
        for index in true_labels
    ]

    predicted_class_names = [
        class_names[index]
        for index in predicted_labels
    ]

    predictions_df = pd.DataFrame(
        {
            "true_label_index":
                true_labels,

            "true_class":
                true_class_names,

            "predicted_label_index":
                predicted_labels,

            "predicted_class":
                predicted_class_names,

            "confidence":
                confidence_scores,

            "correct_prediction":
                (
                    true_labels
                    == predicted_labels
                ),
        }
    )

    predictions_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    print(
        "\nTest predictions saved to:"
    )

    print(
        PREDICTIONS_PATH
    )

    return predictions_df


# =========================================
# Save Evaluation Summary
# =========================================

def save_evaluation_summary(
    test_loss,
    test_accuracy,
    true_labels,
    predicted_labels,
):
    """
    Calculate overall evaluation metrics
    and save a text summary.
    """

    total_images = len(
        true_labels
    )

    correct_predictions = int(
        np.sum(
            true_labels
            == predicted_labels
        )
    )

    incorrect_predictions = (
        total_images
        - correct_predictions
    )

    (
        macro_precision,
        macro_recall,
        macro_f1,
        _,
    ) = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        average="macro",
        zero_division=0,
    )

    (
        weighted_precision,
        weighted_recall,
        weighted_f1,
        _,
    ) = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        average="weighted",
        zero_division=0,
    )

    summary = f"""
======================================================================
RECYCLEVISION Fine-Tuned EfficientNetB0 TEST EVALUATION
======================================================================

MODEL
----------------------------------------------------------------------
Model                       : {MODEL_PATH}

TEST DATASET
----------------------------------------------------------------------
Total Test Images           : {total_images}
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
Fine-Tuned EfficientNetB0 TEST EVALUATION COMPLETE
======================================================================
"""

    SUMMARY_PATH.write_text(
        summary.strip(),
        encoding="utf-8",
    )

    print(summary)

    print(
        "\nEvaluation summary "
        "saved to:"
    )

    print(
        SUMMARY_PATH
    )


# =========================================
# Main
# =========================================

def main():

    print("=" * 70)

    print(
        "RECYCLEVISION Fine-Tuned EfficientNetB0 "
        "TEST EVALUATION"
    )

    print("=" * 70)

    create_output_directories()

    # -------------------------------------
    # Load untouched test dataset
    # -------------------------------------

    print(
        "\nLoading test dataset..."
    )

    (
        _,
        _,
        test_dataset,
        class_names,
    ) = load_datasets()

    print(
        f"Test classes: "
        f"{len(class_names)}"
    )

    # -------------------------------------
    # Load model
    # -------------------------------------

    model = load_trained_model()

    # -------------------------------------
    # Evaluate
    # -------------------------------------

    print(
        "\nEvaluating Fine-Tuned EfficientNetB0 "
        "on untouched test dataset..."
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
    # Predictions
    # -------------------------------------

    (
        true_labels,
        predicted_labels,
        confidence_scores,
        _,
    ) = generate_predictions(
        model,
        test_dataset,
    )

    # -------------------------------------
    # Classification report
    # -------------------------------------

    save_classification_report(
        true_labels,
        predicted_labels,
        class_names,
    )

    # -------------------------------------
    # Confusion matrix
    # -------------------------------------

    save_confusion_matrix(
        true_labels,
        predicted_labels,
        class_names,
    )

    # -------------------------------------
    # Per-class F1
    # -------------------------------------

    save_per_class_f1(
        true_labels,
        predicted_labels,
        class_names,
    )

    # -------------------------------------
    # Predictions CSV
    # -------------------------------------

    save_test_predictions(
        true_labels,
        predicted_labels,
        confidence_scores,
        class_names,
    )

    # -------------------------------------
    # Summary
    # -------------------------------------

    save_evaluation_summary(
        test_loss,
        test_accuracy,
        true_labels,
        predicted_labels,
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "Fine-Tuned EfficientNetB0 TEST "
        "EVALUATION COMPLETE"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()