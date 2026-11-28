"""
=========================================
Module Name : evaluate_finetuned_mobilenet.py

Purpose:
Evaluate the best fine-tuned MobileNetV2
model on the untouched RecycleVision test
dataset.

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
)

from src.preprocessing.data_loader import (
    load_datasets,
)


# =========================================
# Configuration
# =========================================

MODEL_PATH = (
    Path("saved_models")
    / "mobilenet_finetuned_best.keras"
)

REPORT_DIR = Path("reports")

FIGURE_DIR = (
    REPORT_DIR / "figures"
)

METRICS_DIR = (
    REPORT_DIR / "metrics"
)

CLASSIFICATION_REPORT_PATH = (
    METRICS_DIR
    / "mobilenet_finetuned_classification_report.csv"
)

CONFUSION_MATRIX_PATH = (
    METRICS_DIR
    / "mobilenet_finetuned_confusion_matrix.csv"
)

PREDICTIONS_PATH = (
    METRICS_DIR
    / "mobilenet_finetuned_test_predictions.csv"
)

SUMMARY_PATH = (
    METRICS_DIR
    / "mobilenet_finetuned_test_summary.txt"
)

CONFUSION_MATRIX_FIGURE_PATH = (
    FIGURE_DIR
    / "mobilenet_finetuned_confusion_matrix.png"
)

F1_FIGURE_PATH = (
    FIGURE_DIR
    / "mobilenet_finetuned_per_class_f1.png"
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
# Load Fine-Tuned Model
# =========================================

def load_finetuned_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Fine-tuned MobileNetV2 model "
            f"not found:\n"
            f"{MODEL_PATH}"
        )

    print(
        "\nLoading fine-tuned model:"
    )

    print(
        MODEL_PATH
    )

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print(
        "Model loaded successfully."
    )

    return model


# =========================================
# Extract True Labels
# =========================================

def get_true_labels(test_dataset):
    """
    Extract all integer labels from the
    batched test dataset.
    """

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
    """
    Generate class probabilities,
    predicted class indices, and prediction
    confidence values.
    """

    probabilities = model.predict(
        test_dataset,
        verbose=1,
    )

    predicted_labels = np.argmax(
        probabilities,
        axis=1,
    )

    confidence = np.max(
        probabilities,
        axis=1,
    )

    return (
        probabilities,
        predicted_labels,
        confidence,
    )


# =========================================
# Save Classification Report
# =========================================

def save_classification_report(
    true_labels,
    predicted_labels,
    class_names,
):

    report_dict = classification_report(
        true_labels,
        predicted_labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    report_text = classification_report(
        true_labels,
        predicted_labels,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    print(
        "\nCLASSIFICATION REPORT"
    )

    print("-" * 70)

    print(
        report_text
    )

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
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names,
    )

    matrix_df.to_csv(
        CONFUSION_MATRIX_PATH
    )

    print(
        "\nConfusion matrix CSV "
        "saved to:"
    )

    print(
        CONFUSION_MATRIX_PATH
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
        figsize=(14, 12)
    )

    image = axis.imshow(
        matrix,
        interpolation="nearest",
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
        ylabel="True Class",
        xlabel="Predicted Class",
        title=(
            "RecycleVision Fine-Tuned "
            "MobileNetV2 - Confusion Matrix"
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
    )

    for row_index in range(
        matrix.shape[0]
    ):

        for column_index in range(
            matrix.shape[1]
        ):

            value = matrix[
                row_index,
                column_index,
            ]

            text_color = (
                "white"
                if value > threshold
                else "black"
            )

            axis.text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color=text_color,
                fontsize=8,
            )

    figure.tight_layout()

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


# =========================================
# Plot Per-Class F1 Score
# =========================================

def plot_per_class_f1(
    report_dict,
    class_names,
):

    f1_scores = [
        report_dict[
            class_name
        ]["f1-score"]
        for class_name in class_names
    ]

    plt.figure(
        figsize=(12, 7)
    )

    plt.bar(
        class_names,
        f1_scores,
    )

    plt.title(
        "RecycleVision Fine-Tuned "
        "MobileNetV2 - Per-Class F1 Score"
    )

    plt.xlabel(
        "Class"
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
        F1_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        "Per-class F1 figure saved to:"
    )

    print(
        F1_FIGURE_PATH
    )


# =========================================
# Save Test Predictions
# =========================================

def save_test_predictions(
    true_labels,
    predicted_labels,
    confidence,
    class_names,
):

    prediction_df = pd.DataFrame(
        {
            "true_index": true_labels,
            "true_class": [
                class_names[index]
                for index in true_labels
            ],
            "predicted_index": (
                predicted_labels
            ),
            "predicted_class": [
                class_names[index]
                for index
                in predicted_labels
            ],
            "confidence": confidence,
            "correct": (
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
    report_dict,
    prediction_df,
):

    total_images = len(
        prediction_df
    )

    correct_predictions = int(
        prediction_df[
            "correct"
        ].sum()
    )

    incorrect_predictions = (
        total_images
        - correct_predictions
    )

    macro_precision = (
        report_dict[
            "macro avg"
        ]["precision"]
    )

    macro_recall = (
        report_dict[
            "macro avg"
        ]["recall"]
    )

    macro_f1 = (
        report_dict[
            "macro avg"
        ]["f1-score"]
    )

    weighted_precision = (
        report_dict[
            "weighted avg"
        ]["precision"]
    )

    weighted_recall = (
        report_dict[
            "weighted avg"
        ]["recall"]
    )

    weighted_f1 = (
        report_dict[
            "weighted avg"
        ]["f1-score"]
    )

    summary = f"""
======================================================================
RECYCLEVISION FINE-TUNED MOBILENETV2 TEST EVALUATION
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
FINE-TUNED MOBILENETV2 TEST EVALUATION COMPLETE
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
        "\nEvaluation summary saved to:"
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
        "RECYCLEVISION FINE-TUNED "
        "MOBILENETV2 TEST EVALUATION"
    )

    print("=" * 70)

    create_output_directories()

    # -------------------------------------
    # Load test dataset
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
    # Load fine-tuned model
    # -------------------------------------

    model = load_finetuned_model()

    # -------------------------------------
    # Evaluate
    # -------------------------------------

    print(
        "\nEvaluating fine-tuned "
        "MobileNetV2 on untouched "
        "test dataset..."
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
    # True labels
    # -------------------------------------

    true_labels = get_true_labels(
        test_dataset
    )

    # -------------------------------------
    # Predictions
    # -------------------------------------

    print(
        "\nGenerating predictions..."
    )

    (
        _,
        predicted_labels,
        confidence,
    ) = generate_predictions(
        model,
        test_dataset,
    )

    # -------------------------------------
    # Safety validation
    # -------------------------------------

    if (
        len(true_labels)
        != len(predicted_labels)
    ):

        raise ValueError(
            "Number of true labels does "
            "not match number of "
            "predictions."
        )

    # -------------------------------------
    # Classification report
    # -------------------------------------

    report_dict = (
        save_classification_report(
            true_labels,
            predicted_labels,
            class_names,
        )
    )

    # -------------------------------------
    # Confusion matrix
    # -------------------------------------

    matrix = save_confusion_matrix(
        true_labels,
        predicted_labels,
        class_names,
    )

    plot_confusion_matrix(
        matrix,
        class_names,
    )

    # -------------------------------------
    # Per-class F1
    # -------------------------------------

    plot_per_class_f1(
        report_dict,
        class_names,
    )

    # -------------------------------------
    # Predictions
    # -------------------------------------

    prediction_df = (
        save_test_predictions(
            true_labels,
            predicted_labels,
            confidence,
            class_names,
        )
    )

    # -------------------------------------
    # Summary
    # -------------------------------------

    save_evaluation_summary(
        test_loss,
        test_accuracy,
        report_dict,
        prediction_df,
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "FINE-TUNED MOBILENETV2 "
        "TEST EVALUATION COMPLETE"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()