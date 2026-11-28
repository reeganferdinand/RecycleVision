"""
=========================================
Module Name : predict_image.py

Purpose:
Predict the waste category of a single
image using the best RecycleVision
model.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import tkinter as tk

from tkinter import filedialog

from src.prediction.image_preprocessing import (
    preprocess_image,
    get_image_information,
)

from src.prediction.prediction_utils import (
    load_prediction_model,
    predict_probabilities,
    get_predicted_class,
    get_top_predictions,
    print_predictions,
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
# Browse Image
# =========================================

def browse_image():
    """
    Open a Windows file picker for
    selecting an image.
    """

    root = tk.Tk()

    root.withdraw()

    root.attributes(
        "-topmost",
        True,
    )

    file_path = filedialog.askopenfilename(

        title="Select an Image",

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

    return file_path


# =========================================
# Save Prediction CSV
# =========================================

def save_prediction_csv(
    top_predictions,
):
    """
    Save Top-5 predictions.
    """

    dataframe = pd.DataFrame(
        top_predictions
    )

    dataframe["confidence"] *= 100

    output_path = (
        OUTPUT_DIR
        / "prediction_probabilities.csv"
    )

    dataframe.to_csv(
        output_path,
        index=False,
    )

    print(
        f"\nPrediction probabilities saved to:\n"
        f"{output_path}"
    )


# =========================================
# Save Summary
# =========================================

def save_summary(
    image_info,
    predicted_class,
    confidence,
):
    """
    Save prediction summary.
    """

    output_path = (
        OUTPUT_DIR
        / "prediction_summary.txt"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        file.write("=" * 70 + "\n")
        file.write("RECYCLEVISION IMAGE PREDICTION\n")
        file.write("=" * 70 + "\n\n")

        file.write(
            f"Image               : {image_info['filename']}\n"
        )

        file.write(
            f"Image Size          : "
            f"{image_info['width']} x {image_info['height']}\n"
        )

        file.write(
            f"Predicted Class     : "
            f"{predicted_class}\n"
        )

        file.write(
            f"Confidence          : "
            f"{confidence*100:.2f}%\n"
        )

    print(
        f"Prediction summary saved to:\n"
        f"{output_path}"
    )


# =========================================
# Save Visualization
# =========================================

def save_prediction_figure(
    image,
    predicted_class,
    confidence,
):
    """
    Save prediction figure.
    """

    plt.figure(
        figsize=(6, 6)
    )

    plt.imshow(image)

    plt.axis("off")

    plt.title(
        f"{predicted_class}\n"
        f"{confidence*100:.2f}%",
        fontsize=14,
        fontweight="bold",
    )

    output_path = (
        OUTPUT_DIR
        / "prediction_result.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Prediction figure saved to:\n"
        f"{output_path}"
    )


# =========================================
# Main
# =========================================

def main():

    print("=" * 70)
    print("RECYCLEVISION IMAGE PREDICTION")
    print("=" * 70)

    print(
        "\nOpening image browser..."
    )

    image_path = browse_image()

    if not image_path:

        print(
            "\nNo image selected."
        )

        return

    print()

    print(
        f"Selected Image:\n{image_path}"
    )

    print("\nLoading model...")

    model = load_prediction_model()

    print("\nLoading image...")

    image_info = get_image_information(
        image_path
    )

    original_image, image_batch = preprocess_image(
        image_path
    )

    print(
        f"Image      : {image_info['filename']}"
    )

    print(
        f"Size       : "
        f"{image_info['width']} x "
        f"{image_info['height']}"
    )

    print("\nPredicting...")

    probabilities = predict_probabilities(
        model,
        image_batch,
    )

    (
        _,
        predicted_class,
        confidence,
    ) = get_predicted_class(
        probabilities
    )

    top_predictions = get_top_predictions(
        probabilities,
        top_k=5,
    )

    print("\nPrediction")
    print("-" * 40)

    print(
        f"Class      : "
        f"{predicted_class}"
    )

    print(
        f"Confidence : "
        f"{confidence*100:.2f}%"
    )

    print_predictions(
        top_predictions
    )

    save_prediction_csv(
        top_predictions
    )

    save_summary(
        image_info,
        predicted_class,
        confidence,
    )

    save_prediction_figure(
        original_image,
        predicted_class,
        confidence,
    )

    print("\n" + "=" * 70)
    print("IMAGE PREDICTION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()