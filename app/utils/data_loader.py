"""
=========================================
Module Name : data_loader.py

Purpose:
Load reports generated during model
training and evaluation.

Project:
RecycleVision
=========================================
"""

from pathlib import Path

import pandas as pd

# =========================================
# Configuration
# =========================================

BASE_DIR = Path(__file__).resolve().parent.parent.parent

REPORTS_DIR = (
    Path("reports/metrics")
    if Path("reports/metrics").exists()
    else BASE_DIR / "reports" / "metrics"
)

PREDICTIONS_DIR = (
    Path("reports/predictions")
    if Path("reports/predictions").exists()
    else BASE_DIR / "reports" / "predictions"
)

# =========================================
# Generic CSV Loader
# =========================================

def load_csv(file_path):
    """
    Load a CSV file.
    """

    if not Path(file_path).exists():

        return None

    return pd.read_csv(file_path)

# =========================================
# Model Comparison
# =========================================

def load_model_comparison():

    return load_csv(
        REPORTS_DIR /
        "model_comparison.csv"
    )

# =========================================
# Model Ranking
# =========================================

def load_model_ranking():

    return load_csv(
        REPORTS_DIR /
        "model_ranking.csv"
    )

# =========================================
# Per Class Accuracy
# =========================================

def load_per_class_accuracy():

    return load_csv(
        PREDICTIONS_DIR /
        "per_class_accuracy.csv"
    )

# =========================================
# Confidence Summary
# =========================================

def load_confidence_summary():

    return load_csv(
        PREDICTIONS_DIR /
        "confidence_summary.csv"
    )

# =========================================
# Folder Predictions
# =========================================

def load_folder_predictions():

    return load_csv(
        PREDICTIONS_DIR /
        "folder_predictions.csv"
    )

# =========================================
# Misclassified Images
# =========================================

def load_misclassified_images():

    return load_csv(
        PREDICTIONS_DIR /
        "misclassified_images.csv"
    )

# =========================================
# Low Confidence Predictions
# =========================================

def load_low_confidence_predictions():

    return load_csv(
        PREDICTIONS_DIR /
        "low_confidence_predictions.csv"
    )

# =========================================
# Best Model Summary
# =========================================

def load_best_model_summary():

    summary_file = (
        REPORTS_DIR /
        "best_model_summary.txt"
    )

    if not summary_file.exists():

        return None

    summary = {}

    with open(
        summary_file,
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:

            if ":" in line:

                key, value = line.strip().split(
                    ":",
                    1,
                )

                summary[key.strip()] = value.strip()

    return summary