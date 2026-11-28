"""
=========================================
Module Name : predict_multiple.py

Purpose:
Predict multiple images using the
best RecycleVision model.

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
# Browse Images
# =========================================

def browse_images():
    """
    Open file browser to select
    multiple images.
    """

    root = tk.Tk()

    root.withdraw()

    root.attributes(
        "-topmost",
        True,
    )

    image_paths = filedialog.askopenfilenames(

        title="Select Images",

        filetypes=[

            (
                "Image Files",
                "*.jpg *.jpeg *.png *.bmp *.webp",
            ),

            (
                "All Files",
                "*.*",
            ),

        ],

    )

    root.destroy()

    return list(image_paths)


# =========================================
# Main
# =========================================

def main():

    print("=" * 70)
    print("RECYCLEVISION MULTIPLE IMAGE PREDICTION")
    print("=" * 70)

    print("\nOpening image browser...")

    image_paths = browse_images()

    if len(image_paths) == 0:

        print("\nNo images selected.")

        return

    print(
        f"\nSelected Images : {len(image_paths)}"
    )

    print("\nLoading model...")

    model = load_prediction_model()

    prediction_results = []

    print("\nProcessing images...\n")

    total_images = len(image_paths)

    for index, image_path in enumerate(
        image_paths,
        start=1,
    ):

        image_name = Path(
            image_path
        ).name

        (
            _,
            image_batch,
        ) = preprocess_image(
            image_path
        )

        result = predict_single_image(
            model,
            image_batch,
        )

        prediction_results.append(

            {
                "Image": image_name,
                "Prediction": result[
                    "predicted_class"
                ],
                "Confidence (%)": round(
                    result["confidence"] * 100,
                    2,
                ),
            }

        )

        print(

            f"{index}/{total_images}  "
            f"{image_name:<30}"
            f"{result['predicted_class']:<18}"
            f"{result['confidence']*100:6.2f}%"

        )

    dataframe = pd.DataFrame(
        prediction_results
    )

    csv_path = (
        OUTPUT_DIR
        / "batch_predictions.csv"
    )

    dataframe.to_csv(
        csv_path,
        index=False,
    )

    print()

    print("=" * 70)

    print(
        f"Images Processed : {total_images}"
    )

    print(
        f"CSV Saved To     :\n{csv_path}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()