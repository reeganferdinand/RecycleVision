"""
=========================================
Module Name : model_comparison.py

Purpose:
Automatically compare all trained
RecycleVision deep learning models.

The script reads evaluation summary
files, extracts model metrics,
creates comparison tables,
generates visualizations,
and determines the best model.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from pathlib import Path
import re

import matplotlib.pyplot as plt
import pandas as pd


# =========================================
# Directories
# =========================================

REPORT_DIR = Path("reports")

METRICS_DIR = (
    REPORT_DIR
    / "metrics"
)

FIGURES_DIR = (
    REPORT_DIR
    / "figures"
)

METRICS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# =========================================
# Summary Files
# =========================================

MODEL_SUMMARY_FILES = {

    "Custom CNN":
        "custom_cnn_test_summary.txt",

    "MobileNetV2":
        "mobilenet_test_summary.txt",

    "MobileNetV2 Fine-Tuned":
        "mobilenet_finetuned_test_summary.txt",

    "EfficientNetB0":
        "efficientnet_test_summary.txt",

    "EfficientNetB0 Fine-Tuned":
        "efficientnet_finetuned_test_summary.txt",
}


# =========================================
# Regex Patterns
# =========================================

METRIC_PATTERNS = {

    "test_loss":
        r"Test Loss\s*:\s*([0-9.]+)",

    "test_accuracy":
        r"Test Accuracy \(%\)\s*:\s*([0-9.]+)",

    "macro_precision":
        r"Macro Precision\s*:\s*([0-9.]+)",

    "macro_recall":
        r"Macro Recall\s*:\s*([0-9.]+)",

    "macro_f1":
        r"Macro F1 Score\s*:\s*([0-9.]+)",

    "weighted_precision":
        r"Weighted Precision\s*:\s*([0-9.]+)",

    "weighted_recall":
        r"Weighted Recall\s*:\s*([0-9.]+)",

    "weighted_f1":
        r"Weighted F1 Score\s*:\s*([0-9.]+)",

    "correct":
        r"Correct Predictions\s*:\s*([0-9]+)",

    "incorrect":
        r"Incorrect Predictions\s*:\s*([0-9]+)",
}

# =========================================
# Utility Functions
# =========================================

def extract_metric(
    text,
    pattern,
    metric_name,
):
    """
    Extract a metric from the
    evaluation summary using regex.
    """

    match = re.search(
        pattern,
        text,
        flags=re.MULTILINE,
    )

    if match is None:

        raise ValueError(
            f"Unable to locate "
            f"'{metric_name}' "
            f"in summary file."
        )

    return match.group(1)


def read_summary_file(
    model_name,
    filename,
):
    """
    Read one evaluation summary
    and extract all metrics.
    """

    summary_path = (
        METRICS_DIR
        / filename
    )

    if not summary_path.exists():

        raise FileNotFoundError(
            summary_path
        )

    text = summary_path.read_text(
        encoding="utf-8",
    )

    metrics = {

        "Model":
            model_name,

        "Test Loss":
            float(
                extract_metric(
                    text,
                    METRIC_PATTERNS["test_loss"],
                    "Test Loss",
                )
            ),

        "Test Accuracy":
            float(
                extract_metric(
                    text,
                    METRIC_PATTERNS["test_accuracy"],
                    "Test Accuracy",
                )
            ),

        "Macro Precision":
            float(
                extract_metric(
                    text,
                    METRIC_PATTERNS["macro_precision"],
                    "Macro Precision",
                )
            ),

        "Macro Recall":
            float(
                extract_metric(
                    text,
                    METRIC_PATTERNS["macro_recall"],
                    "Macro Recall",
                )
            ),

        "Macro F1":
            float(
                extract_metric(
                    text,
                    METRIC_PATTERNS["macro_f1"],
                    "Macro F1",
                )
            ),

        "Weighted Precision":
            float(
                extract_metric(
                    text,
                    METRIC_PATTERNS["weighted_precision"],
                    "Weighted Precision",
                )
            ),

        "Weighted Recall":
            float(
                extract_metric(
                    text,
                    METRIC_PATTERNS["weighted_recall"],
                    "Weighted Recall",
                )
            ),

        "Weighted F1":
            float(
                extract_metric(
                    text,
                    METRIC_PATTERNS["weighted_f1"],
                    "Weighted F1",
                )
            ),

        "Correct Predictions":
            int(
                extract_metric(
                    text,
                    METRIC_PATTERNS["correct"],
                    "Correct Predictions",
                )
            ),

        "Incorrect Predictions":
            int(
                extract_metric(
                    text,
                    METRIC_PATTERNS["incorrect"],
                    "Incorrect Predictions",
                )
            ),
    }

    return metrics


# =========================================
# Load All Models
# =========================================

def load_all_model_metrics():
    """
    Read every evaluation summary
    automatically.
    """

    all_models = []

    print("=" * 70)
    print("LOADING MODEL EVALUATION SUMMARIES")
    print("=" * 70)

    for model_name, filename in MODEL_SUMMARY_FILES.items():

        print(
            f"Reading: {filename}"
        )

        metrics = read_summary_file(
            model_name,
            filename,
        )

        all_models.append(
            metrics
        )

    dataframe = pd.DataFrame(
        all_models
    )

    return dataframe

# =========================================
# Model Comparison
# =========================================

def build_comparison_table(
    dataframe,
):
    """
    Build the final comparison table.

    This function:

    • Sorts models by accuracy
    • Assigns ranks
    • Calculates improvements
    • Calculates prediction error
    """

    print("\n" + "=" * 70)
    print("BUILDING MODEL COMPARISON")
    print("=" * 70)

    dataframe = dataframe.sort_values(
        by="Test Accuracy",
        ascending=False,
    ).reset_index(
        drop=True,
    )

    dataframe.insert(
        0,
        "Rank",
        range(
            1,
            len(dataframe) + 1,
        ),
    )

    baseline_accuracy = dataframe.loc[
        dataframe["Model"] == "Custom CNN",
        "Test Accuracy",
    ].iloc[0]

    dataframe[
        "Accuracy Improvement"
    ] = (
        dataframe["Test Accuracy"]
        - baseline_accuracy
    )

    dataframe[
        "Prediction Error"
    ] = (
        100
        - dataframe["Test Accuracy"]
    )

    dataframe[
        "Correct Prediction Rate"
    ] = (
        dataframe["Correct Predictions"]
        /
        (
            dataframe["Correct Predictions"]
            +
            dataframe["Incorrect Predictions"]
        )
        * 100
    )

    dataframe[
        "Incorrect Prediction Rate"
    ] = (
        100
        - dataframe[
            "Correct Prediction Rate"
        ]
    )

    print()

    for _, row in dataframe.iterrows():

        if row["Rank"] == 1:
            medal = "🥇"

        elif row["Rank"] == 2:
            medal = "🥈"

        elif row["Rank"] == 3:
            medal = "🥉"

        else:
            medal = " "

        print(
            f"{medal} "
            f"{row['Rank']:>2}  "
            f"{row['Model']:<30}"
            f"{row['Test Accuracy']:>8.2f}%"
        )

    return dataframe

# =========================================
# Export Reports
# =========================================

def export_reports(
    dataframe,
):
    """
    Export all comparison reports.

    Generates:
        • model_comparison.csv
        • model_ranking.csv
        • model_improvements.csv
        • best_model_summary.txt
    """

    print("\n" + "=" * 70)
    print("EXPORTING REPORTS")
    print("=" * 70)

    # -------------------------------------
    # Complete comparison
    # -------------------------------------

    comparison_csv = (
        METRICS_DIR
        / "model_comparison.csv"
    )

    dataframe.to_csv(
        comparison_csv,
        index=False,
    )

    print(
        f"Comparison CSV saved to:\n"
        f"{comparison_csv}"
    )

    # -------------------------------------
    # Ranking
    # -------------------------------------

    ranking_csv = (
        METRICS_DIR
        / "model_ranking.csv"
    )

    dataframe[
        [
            "Rank",
            "Model",
            "Test Accuracy",
            "Test Loss",
            "Macro F1",
            "Weighted F1",
        ]
    ].to_csv(
        ranking_csv,
        index=False,
    )

    print(
        f"Ranking CSV saved to:\n"
        f"{ranking_csv}"
    )

    # -------------------------------------
    # Improvements
    # -------------------------------------

    improvement_csv = (
        METRICS_DIR
        / "model_improvements.csv"
    )

    dataframe[
        [
            "Model",
            "Accuracy Improvement",
            "Prediction Error",
        ]
    ].to_csv(
        improvement_csv,
        index=False,
    )

    print(
        f"Improvement CSV saved to:\n"
        f"{improvement_csv}"
    )

    # -------------------------------------
    # Best Model Summary
    # -------------------------------------

    best_model = dataframe.iloc[0]

    summary_file = (
        METRICS_DIR
        / "best_model_summary.txt"
    )

    with open(
        summary_file,
        "w",
        encoding="utf-8",
    ) as file:

        file.write("=" * 70 + "\n")
        file.write("RECYCLEVISION BEST MODEL SUMMARY\n")
        file.write("=" * 70 + "\n\n")

        file.write(
            f"Best Model               : "
            f"{best_model['Model']}\n"
        )

        file.write(
            f"Rank                     : "
            f"{best_model['Rank']}\n"
        )

        file.write(
            f"Test Accuracy (%)        : "
            f"{best_model['Test Accuracy']:.2f}\n"
        )

        file.write(
            f"Test Loss                : "
            f"{best_model['Test Loss']:.4f}\n"
        )

        file.write(
            f"Macro Precision          : "
            f"{best_model['Macro Precision']:.4f}\n"
        )

        file.write(
            f"Macro Recall             : "
            f"{best_model['Macro Recall']:.4f}\n"
        )

        file.write(
            f"Macro F1                 : "
            f"{best_model['Macro F1']:.4f}\n"
        )

        file.write(
            f"Weighted Precision       : "
            f"{best_model['Weighted Precision']:.4f}\n"
        )

        file.write(
            f"Weighted Recall          : "
            f"{best_model['Weighted Recall']:.4f}\n"
        )

        file.write(
            f"Weighted F1              : "
            f"{best_model['Weighted F1']:.4f}\n"
        )

        file.write(
            f"Correct Predictions      : "
            f"{int(best_model['Correct Predictions'])}\n"
        )

        file.write(
            f"Incorrect Predictions    : "
            f"{int(best_model['Incorrect Predictions'])}\n"
        )

        file.write(
            f"Prediction Error (%)     : "
            f"{best_model['Prediction Error']:.2f}\n"
        )

        file.write(
            f"Improvement over Baseline: "
            f"{best_model['Accuracy Improvement']:.2f}%\n"
        )

        file.write("\n")
        file.write("=" * 70 + "\n")

    print(
        f"Best model summary saved to:\n"
        f"{summary_file}"
    )

# =========================================
# Visualization
# =========================================

def create_bar_chart(
    dataframe,
    metric,
    title,
    y_label,
    filename,
    ascending=False,
):
    """
    Create a professional comparison chart.
    """

    chart_data = dataframe.sort_values(
        by=metric,
        ascending=ascending,
    )

    plt.figure(
        figsize=(11, 6),
    )

    bars = plt.bar(
        chart_data["Model"],
        chart_data[metric],
    )

    plt.title(
        title,
        fontsize=16,
        fontweight="bold",
    )

    plt.ylabel(
        y_label,
        fontsize=12,
    )

    plt.xticks(
        rotation=20,
        ha="right",
    )

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.30,
    )

    # Value labels

    for bar in bars:

        value = (
            bar.get_height()
        )

        if metric in [
            "Correct Predictions",
            "Incorrect Predictions",
        ]:

            label = (
                f"{int(value)}"
            )

        elif "%" in y_label:

            label = (
                f"{value:.2f}%"
            )

        else:

            label = (
                f"{value:.4f}"
            )

        plt.text(
            bar.get_x()
            + bar.get_width() / 2,
            value,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()

    output_path = (
        FIGURES_DIR
        / filename
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Figure saved:\n"
        f"{output_path}"
    )


# =========================================
# Generate All Charts
# =========================================

def generate_visualizations(
    dataframe,
):
    """
    Generate all comparison charts.
    """

    print("\n" + "=" * 70)
    print("GENERATING COMPARISON FIGURES")
    print("=" * 70)

    chart_config = [

        (
            "Test Accuracy",
            "Model Accuracy Comparison",
            "Accuracy (%)",
            "model_accuracy_comparison.png",
            False,
        ),

        (
            "Test Loss",
            "Model Loss Comparison",
            "Loss",
            "model_loss_comparison.png",
            True,
        ),

        (
            "Macro Precision",
            "Macro Precision Comparison",
            "Score",
            "model_macro_precision.png",
            False,
        ),

        (
            "Macro Recall",
            "Macro Recall Comparison",
            "Score",
            "model_macro_recall.png",
            False,
        ),

        (
            "Macro F1",
            "Macro F1 Comparison",
            "Score",
            "model_macro_f1_comparison.png",
            False,
        ),

        (
            "Weighted Precision",
            "Weighted Precision Comparison",
            "Score",
            "model_weighted_precision.png",
            False,
        ),

        (
            "Weighted Recall",
            "Weighted Recall Comparison",
            "Score",
            "model_weighted_recall.png",
            False,
        ),

        (
            "Weighted F1",
            "Weighted F1 Comparison",
            "Score",
            "model_weighted_f1_comparison.png",
            False,
        ),

        (
            "Correct Predictions",
            "Correct Predictions",
            "Images",
            "model_correct_predictions.png",
            False,
        ),

        (
            "Incorrect Predictions",
            "Incorrect Predictions",
            "Images",
            "model_incorrect_predictions.png",
            True,
        ),
    ]

    for (
        metric,
        title,
        ylabel,
        filename,
        ascending,
    ) in chart_config:

        create_bar_chart(
            dataframe=dataframe,
            metric=metric,
            title=title,
            y_label=ylabel,
            filename=filename,
            ascending=ascending,
        )

# =========================================
# Console Summary
# =========================================

def print_summary(
    dataframe,
):
    """
    Print a professional comparison summary
    to the console.
    """

    print("\n" + "=" * 70)
    print("RECYCLEVISION MODEL COMPARISON SUMMARY")
    print("=" * 70)

    display_columns = [

        "Rank",
        "Model",
        "Test Accuracy",
        "Test Loss",
        "Macro F1",
        "Weighted F1",

    ]

    print()

    print(
        dataframe[
            display_columns
        ].to_string(
            index=False,
            justify="center",
            col_space=15,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n" + "=" * 70)
    print("MODEL RANKINGS")
    print("=" * 70)

    medals = {

        1: "🥇",
        2: "🥈",
        3: "🥉",

    }

    for _, row in dataframe.iterrows():

        medal = medals.get(
            row["Rank"],
            " ",
        )

        print(

            f"{medal} "
            f"Rank {row['Rank']:<2} "
            f"{row['Model']:<32}"
            f"{row['Test Accuracy']:>7.2f}%"

        )

    best_model = dataframe.iloc[0]

    print("\n" + "=" * 70)
    print("BEST MODEL")
    print("=" * 70)

    print(
        f"Model                : "
        f"{best_model['Model']}"
    )

    print(
        f"Accuracy             : "
        f"{best_model['Test Accuracy']:.2f}%"
    )

    print(
        f"Loss                 : "
        f"{best_model['Test Loss']:.4f}"
    )

    print(
        f"Macro F1             : "
        f"{best_model['Macro F1']:.4f}"
    )

    print(
        f"Weighted F1          : "
        f"{best_model['Weighted F1']:.4f}"
    )

    print(
        f"Correct Predictions  : "
        f"{int(best_model['Correct Predictions'])}"
    )

    print(
        f"Incorrect Predictions: "
        f"{int(best_model['Incorrect Predictions'])}"
    )

    print()

    baseline = dataframe.loc[
        dataframe["Model"] == "Custom CNN"
    ].iloc[0]

    improvement = (
        best_model["Test Accuracy"]
        -
        baseline["Test Accuracy"]
    )

    reduction = (
        baseline["Incorrect Predictions"]
        -
        best_model["Incorrect Predictions"]
    )

    print("=" * 70)
    print("IMPROVEMENT OVER BASELINE")
    print("=" * 70)

    print(
        f"Baseline Model : "
        f"{baseline['Model']}"
    )

    print(
        f"Best Model     : "
        f"{best_model['Model']}"
    )

    print(
        f"Accuracy Gain  : "
        f"{improvement:.2f}%"
    )

    print(
        f"Error Reduction: "
        f"{reduction} images"
    )

    print("\n" + "=" * 70)

# =========================================
# Main Pipeline
# =========================================

def main():
    """
    Execute the complete model comparison
    pipeline.
    """

    print("=" * 70)
    print("RECYCLEVISION MODEL COMPARISON")
    print("=" * 70)

    dataframe = load_all_model_metrics()

    dataframe = build_comparison_table(
        dataframe,
    )

    export_reports(
        dataframe,
    )

    generate_visualizations(
        dataframe,
    )

    print_summary(
        dataframe,
    )

    print("\n" + "=" * 70)
    print("MODEL COMPARISON COMPLETE")
    print("=" * 70)


# =========================================
# Footer
# =========================================

import time


def print_footer():

    print("\n")

    print("=" * 70)
    print("RECYCLEVISION MODEL COMPARISON COMPLETE")
    print("=" * 70)

    print()

    print("Project")
    print("-" * 70)
    print(
        "RecycleVision - Garbage Image Classification "
        "Using Deep Learning"
    )

    print()

    print("Comparison Summary")
    print("-" * 70)
    print("✓ Evaluation summaries loaded")
    print("✓ Metrics extracted")
    print("✓ Models ranked")
    print("✓ CSV reports generated")
    print("✓ Best model selected")
    print("✓ Visualizations generated")

    print()

    print("Generated Reports")
    print("-" * 70)

    print(METRICS_DIR)

    print()

    print("Generated Figures")
    print("-" * 70)

    print(FIGURES_DIR)

    print()

    print("=" * 70)
    print("END OF MODEL COMPARISON")
    print("=" * 70)


# =========================================
# Entry Point
# =========================================

if __name__ == "__main__":

    start_time = time.perf_counter()

    try:

        main()

        end_time = time.perf_counter()

        print()

        print(
            f"Execution Time : "
            f"{end_time - start_time:.2f} seconds"
        )

        print_footer()

    except FileNotFoundError as error:

        print()

        print("=" * 70)
        print("ERROR")
        print("=" * 70)

        print(error)

        print(
            "\nOne or more evaluation summary files "
            "could not be found."
        )

    except ValueError as error:

        print()

        print("=" * 70)
        print("ERROR")
        print("=" * 70)

        print(error)

        print(
            "\nOne or more evaluation summaries "
            "contain missing or invalid metrics."
        )

    except Exception as error:

        print()

        print("=" * 70)
        print("UNEXPECTED ERROR")
        print("=" * 70)

        print(type(error).__name__)
        print(error)