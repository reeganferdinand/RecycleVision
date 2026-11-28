"""
=========================================
Module Name : prediction_service.py

Purpose:
Central prediction engine for
RecycleVision.

Provides reusable prediction services
for:

• Single Image Prediction
• Multiple Image Prediction
• Folder Prediction
• Streamlit Application
• Command Line Utilities

Project:
RecycleVision
=========================================
"""

from pathlib import Path
from typing import List
from typing import Dict
from typing import Optional

import pandas as pd
import tensorflow as tf

from src.prediction.image_preprocessing import (
    preprocess_image,
    get_image_information,
)

from src.prediction.prediction_utils import (
    predict_probabilities,
    get_predicted_class,
    get_top_predictions,
)

# =========================================
# Configuration
# =========================================

MODEL_PATH = Path(
    "saved_models"
    "/efficientnet_finetuned_best.keras"
)

SUPPORTED_EXTENSIONS = (

    ".jpg",

    ".jpeg",

    ".png",

    ".bmp",

    ".webp",

)

DEFAULT_TOP_K = 5

# =========================================
# Model Cache
# =========================================

_MODEL = None

# =========================================
# Load Model
# =========================================

def load_model():
    """
    Load the trained model.

    The model is cached after the first
    load so repeated predictions are
    significantly faster.
    """

    global _MODEL

    if _MODEL is None:

        if not MODEL_PATH.exists():

            raise FileNotFoundError(

                f"\nModel not found:\n"

                f"{MODEL_PATH}"

            )

        print()

        print(
            "Loading trained model..."
        )

        _MODEL = tf.keras.models.load_model(
            MODEL_PATH
        )

        print(
            "Model loaded successfully."
        )

    return _MODEL

# =========================================
# Validate Image
# =========================================

def validate_image(
    image_path,
):
    """
    Validate an image path.
    """

    image_path = Path(
        image_path
    )

    if not image_path.exists():

        raise FileNotFoundError(

            f"\nImage not found:\n"

            f"{image_path}"

        )

    if image_path.suffix.lower() not in (
        SUPPORTED_EXTENSIONS
    ):

        raise ValueError(

            f"\nUnsupported image format:\n"

            f"{image_path.suffix}"

        )

    return image_path

# =========================================
# Validate Folder
# =========================================

def validate_folder(
    folder_path,
):
    """
    Validate folder.
    """

    folder = Path(
        folder_path
    )

    if not folder.exists():

        raise FileNotFoundError(

            f"\nFolder not found:\n"

            f"{folder}"

        )

    return folder

# =========================================
# Find Images
# =========================================

def find_images(
    folder_path,
):
    """
    Return every supported image
    inside a folder recursively.
    """

    folder = validate_folder(
        folder_path
    )

    image_paths = []

    for extension in (
        SUPPORTED_EXTENSIONS
    ):

        image_paths.extend(

            folder.rglob(
                f"*{extension}"
            )

        )

    return sorted(
        image_paths
    )

# =========================================
# Predict Image
# =========================================

def predict_image(
    image_path,
    model=None,
    top_k=DEFAULT_TOP_K,
):
    """
    Predict a single image.

    Returns a dictionary containing
    prediction details.
    """

    image_path = validate_image(
        image_path
    )

    if model is None:

        model = load_model()

    image_info = get_image_information(
        image_path
    )

    (
        original_image,
        image_batch,
    ) = preprocess_image(
        image_path
    )

    probabilities = predict_probabilities(
        model,
        image_batch,
    )

    (
        predicted_index,
        predicted_class,
        confidence,
    ) = get_predicted_class(
        probabilities
    )

    top_predictions = (
        get_top_predictions(
            probabilities,
            top_k=top_k,
        )
    )

    return {

        "image_path": str(
            image_path
        ),

        "filename": image_info[
            "filename"
        ],

        "width": image_info[
            "width"
        ],

        "height": image_info[
            "height"
        ],

        "predicted_index":
            predicted_index,

        "predicted_class":
            predicted_class,

        "confidence":
            confidence,

        "confidence_percent":
            round(
                confidence * 100,
                2,
            ),

        "probabilities":
            probabilities,

        "top_predictions":
            top_predictions,

        "original_image":
            original_image,

    }

# =========================================
# Predict Multiple Images
# =========================================

def predict_multiple_images(
    image_paths,
    model=None,
    top_k=DEFAULT_TOP_K,
):
    """
    Predict multiple images.
    """

    if model is None:

        model = load_model()

    results = []

    total = len(
        image_paths
    )

    print()

    print(
        f"Predicting "
        f"{total} image(s)..."
    )

    print()

    for index, image_path in enumerate(

        image_paths,

        start=1,

    ):

        print(

            f"[{index}/{total}] "

            f"{Path(image_path).name}"

        )

        prediction = predict_image(

            image_path,

            model=model,

            top_k=top_k,

        )

        results.append(
            prediction
        )

    print()

    print(
        "Prediction completed."
    )

    return results

# =========================================
# Predict Folder
# =========================================

def predict_folder(
    folder_path,
    model=None,
    top_k=DEFAULT_TOP_K,
):
    """
    Predict every supported image inside
    a folder recursively.

    Returns a pandas DataFrame.
    """

    folder = validate_folder(
        folder_path
    )

    image_paths = find_images(
        folder
    )

    if len(image_paths) == 0:

        raise ValueError(

            "\nNo supported images found."

        )

    if model is None:

        model = load_model()

    print()

    print(
        f"Images Found : {len(image_paths)}"
    )

    print()

    results = []

    total = len(
        image_paths
    )

    correct_predictions = 0

    for index, image_path in enumerate(

        image_paths,

        start=1,

    ):

        prediction = predict_image(

            image_path,

            model=model,

            top_k=top_k,

        )

        actual_class = (
            image_path.parent.name
        )

        predicted_class = (
            prediction[
                "predicted_class"
            ]
        )

        is_correct = (
            actual_class
            == predicted_class
        )

        if is_correct:

            correct_predictions += 1

        results.append(

            {

                "Image":
                    prediction["filename"],

                "Image Path":
                    prediction["image_path"],

                "Actual Class":
                    actual_class,

                "Predicted Class":
                    predicted_class,

                "Confidence (%)":
                    prediction[
                        "confidence_percent"
                    ],

                "Correct":
                    is_correct,

            }

        )

        print(

            f"[{index}/{total}] "

            f"{prediction['filename']:<30}"

            f"{predicted_class:<18}"

            f"{prediction['confidence_percent']:6.2f}%"

        )

    dataframe = pd.DataFrame(
        results
    )

    total_images = len(
        dataframe
    )

    incorrect_predictions = (
        total_images
        - correct_predictions
    )

    accuracy = (
        correct_predictions
        / total_images
    ) * 100

    print()

    print("=" * 70)

    print(
        "FOLDER PREDICTION SUMMARY"
    )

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
        f"Accuracy              : "
        f"{accuracy:.2f}%"
    )

    print()

    return dataframe

# =========================================
# Convert Predictions To DataFrame
# =========================================

def predictions_to_dataframe(
    predictions,
):
    """
    Convert prediction results into
    a pandas DataFrame.
    """

    rows = []

    for prediction in predictions:

        rows.append(

            {

                "Image":
                    prediction["filename"],

                "Predicted Class":
                    prediction["predicted_class"],

                "Confidence (%)":
                    prediction[
                        "confidence_percent"
                    ],

            }

        )

    return pd.DataFrame(
        rows
    )


# =========================================
# Save DataFrame
# =========================================

def save_dataframe(
    dataframe,
    output_path,
):
    """
    Save a dataframe to CSV.
    """

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(

        parents=True,

        exist_ok=True,

    )

    dataframe.to_csv(

        output_path,

        index=False,

    )

    print()

    print(
        f"CSV Saved:\n{output_path}"
    )

    return output_path


# =========================================
# Save Prediction Summary
# =========================================

def save_prediction_summary(
    prediction,
    output_path,
):
    """
    Save a single prediction summary.
    """

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(

        parents=True,

        exist_ok=True,

    )

    with open(

        output_path,

        "w",

        encoding="utf-8",

    ) as file:

        file.write("=" * 70 + "\n")

        file.write(
            "RECYCLEVISION PREDICTION SUMMARY\n"
        )

        file.write("=" * 70 + "\n\n")

        file.write(

            f"Image                : "

            f"{prediction['filename']}\n"

        )

        file.write(

            f"Predicted Class      : "

            f"{prediction['predicted_class']}\n"

        )

        file.write(

            f"Confidence           : "

            f"{prediction['confidence_percent']:.2f}%\n"

        )

        file.write("\n")

        file.write(
            "Top Predictions\n"
        )

        file.write("-" * 70 + "\n")

        for rank, item in enumerate(

            prediction["top_predictions"],

            start=1,

        ):

            file.write(

                f"{rank}. "

                f"{item['class']:<20}"

                f"{item['confidence']*100:6.2f}%\n"

            )

    print()

    print(
        f"Summary Saved:\n{output_path}"
    )

    return output_path


# =========================================
# Save Multiple Predictions
# =========================================

def save_prediction_results(
    predictions,
    output_path,
):
    """
    Save multiple prediction results.
    """

    dataframe = predictions_to_dataframe(
        predictions
    )

    return save_dataframe(

        dataframe,

        output_path,

    )

# =========================================
# Prediction Statistics
# =========================================

def get_prediction_statistics(
    dataframe,
):
    """
    Return summary statistics for a
    prediction dataframe.
    """

    statistics = {

        "total_predictions":
            len(dataframe),

        "average_confidence":
            round(

                dataframe[
                    "Confidence (%)"
                ].mean(),

                2,

            ),

        "highest_confidence":
            round(

                dataframe[
                    "Confidence (%)"
                ].max(),

                2,

            ),

        "lowest_confidence":
            round(

                dataframe[
                    "Confidence (%)"
                ].min(),

                2,

            ),

    }

    if "Correct" in dataframe.columns:

        correct = int(
            dataframe["Correct"].sum()
        )

        total = len(dataframe)

        statistics["correct_predictions"] = correct

        statistics["incorrect_predictions"] = (
            total - correct
        )

        statistics["accuracy"] = round(
            (correct / total) * 100,
            2,
        )

    return statistics


# =========================================
# Low Confidence Predictions
# =========================================

def get_low_confidence_predictions(
    dataframe,
    threshold=70,
):
    """
    Return predictions below the
    specified confidence threshold.
    """

    return dataframe[
        dataframe[
            "Confidence (%)"
        ] < threshold
    ]


# =========================================
# Model Information
# =========================================

def get_model_information():
    """
    Return basic information about the
    loaded model.
    """

    model = load_model()

    return {

        "model_name":
            model.name,

        "input_shape":
            model.input_shape,

        "output_shape":
            model.output_shape,

        "model_path":
            str(MODEL_PATH),

    }


# =========================================
# Service Validation
# =========================================

def validate_prediction_service():
    """
    Validate the prediction service.
    """

    print("=" * 70)
    print("RECYCLEVISION PREDICTION SERVICE")
    print("=" * 70)

    model = load_model()

    print()

    print(
        "Validation Status : PASSED"
    )

    print()

    print(
        f"Model Name      : "
        f"{model.name}"
    )

    print(
        f"Input Shape     : "
        f"{model.input_shape}"
    )

    print(
        f"Output Shape    : "
        f"{model.output_shape}"
    )

    print(
        f"Supported Types : "
        f"{len(SUPPORTED_EXTENSIONS)}"
    )

    print(
        f"Top-K Default   : "
        f"{DEFAULT_TOP_K}"
    )

    print()

    print("=" * 70)


# =========================================
# Main
# =========================================

def main():

    validate_prediction_service()


if __name__ == "__main__":

    main()