"""
=========================================
Module Name : predict_folder.py

Purpose:
Predict all images inside a selected
folder using the best RecycleVision
model.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import pandas as pd

from src.prediction.image_preprocessing import (
    preprocess_image,
)

from src.prediction.prediction_utils import (
    load_prediction_model,
    predict_single_image,
)

from src.prediction.folder_evaluation import (
    save_folder_predictions,
    save_misclassified_images,
    save_low_confidence_predictions,
    save_confidence_summary,
    save_per_class_accuracy,
    save_confusion_matrix,
    print_evaluation_summary,
    validate_prediction_dataframe,
)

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

SUPPORTED_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
)


# =========================================
# Browse Folder
# =========================================

def browse_folder():
    """
    Open folder browser.
    """

    root = tk.Tk()

    root.withdraw()

    root.attributes(
        "-topmost",
        True,
    )

    folder = filedialog.askdirectory(
        title="Select Image Folder"
    )

    root.destroy()

    return folder


# =========================================
# Find Images
# =========================================

def find_images(folder):

    image_paths = []

    for extension in SUPPORTED_EXTENSIONS:

        image_paths.extend(

            Path(folder).rglob(
                f"*{extension}"
            )

        )

    return sorted(image_paths)


# =========================================
# Main
# =========================================

def main():

    print("=" * 70)
    print("RECYCLEVISION FOLDER PREDICTION")
    print("=" * 70)

    print("\nOpening folder browser...")

    folder = browse_folder()

    if not folder:

        print("\nNo folder selected.")

        return

    image_paths = find_images(folder)

    if len(image_paths) == 0:

        print("\nNo images found.")

        return

    print(
        f"\nImages Found : {len(image_paths)}"
    )

    print("\nLoading model...")

    model = load_prediction_model()

    results = []

    total = len(image_paths)

    correct_predictions = 0

    print("\nProcessing images...\n")

    for index, image_path in enumerate(
        image_paths,
        start=1,
    ):

        (
            _,
            image_batch,
        ) = preprocess_image(
            image_path
        )

        prediction = predict_single_image(
            model,
            image_batch,
        )

        confidence = (
            prediction["confidence"] * 100
        )

        actual_class = image_path.parent.name

        predicted_class = prediction[
            "predicted_class"
        ]

        is_correct = (
            actual_class == predicted_class
        )

        status = "✓" if is_correct else "✗"

        print(

            f"{index}/{total} "

            f"{image_path.name:<28}"

            f"{actual_class:<15}"

            f"{predicted_class:<18}"

            f"{confidence:6.2f}%   "

            f"{status}"

        )

        results.append(

            {

                "Image": image_path.name,

                "Actual Class": actual_class,

                "Predicted Class": predicted_class,

                "Confidence (%)": round(
                    confidence,
                    2,
                ),

                "Correct": is_correct,

            }

        )

        if is_correct:

            correct_predictions += 1

    dataframe = pd.DataFrame(
        results
    )

    validate_prediction_dataframe(
        dataframe,
    )

    prediction_csv = (
        save_folder_predictions(
            dataframe,
        )
    )

    misclassified_csv = (
        save_misclassified_images(
            dataframe,
        )
    )

    low_confidence_csv = (
        save_low_confidence_predictions(
            dataframe,
            threshold=70,
        )
    )

    confidence_summary_csv = (
        save_confidence_summary(
            dataframe,
        )
    )

    per_class_csv = (
        save_per_class_accuracy(
            dataframe,
        )
    )

    confusion_matrix_path = (
        save_confusion_matrix(
            dataframe,
        )
    )

    print_evaluation_summary(
        dataframe,
        prediction_csv,
        misclassified_csv,
        low_confidence_csv,
        confidence_summary_csv,
        per_class_csv,
    )


if __name__ == "__main__":
    main()