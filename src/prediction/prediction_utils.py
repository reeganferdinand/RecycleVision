"""
=========================================
Module Name : prediction_utils.py

Purpose:
Utility functions for loading trained
RecycleVision models and performing
image classification inference.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from pathlib import Path

import numpy as np
import tensorflow as tf


# =========================================
# Configuration
# =========================================

MODEL_PATH = Path(
    "saved_models/efficientnet_finetuned_best.keras"
)

CLASS_NAMES = [
    "battery",
    "biological",
    "brown-glass",
    "cardboard",
    "clothes",
    "green-glass",
    "metal",
    "paper",
    "plastic",
    "shoes",
    "trash",
    "white-glass",
]


# =========================================
# Load Model
# =========================================

def load_prediction_model():
    """
    Load the trained model.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    print("\nLoading trained model...")

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print("Model loaded successfully.")

    return model


# =========================================
# Predict Probabilities
# =========================================

def predict_probabilities(
    model,
    image_batch,
):
    """
    Return probability vector.
    """

    probabilities = model.predict(
        image_batch,
        verbose=0,
    )[0]

    return probabilities


# =========================================
# Predicted Class
# =========================================

def get_predicted_class(
    probabilities,
):
    """
    Return predicted class information.
    """

    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_class = CLASS_NAMES[
        predicted_index
    ]

    confidence = float(
        probabilities[predicted_index]
    )

    return (
        predicted_index,
        predicted_class,
        confidence,
    )


# =========================================
# Top K Predictions
# =========================================

def get_top_predictions(
    probabilities,
    top_k=5,
):
    """
    Return Top-K predictions.
    """

    indices = np.argsort(
        probabilities
    )[::-1][:top_k]

    predictions = []

    for index in indices:

        predictions.append(
            {
                "class": CLASS_NAMES[index],
                "confidence": float(
                    probabilities[index]
                ),
            }
        )

    return predictions


# =========================================
# Print Predictions
# =========================================

def print_predictions(
    top_predictions,
):
    """
    Display Top-K predictions.
    """

    print("\nTop Predictions")
    print("-" * 40)

    for rank, prediction in enumerate(
        top_predictions,
        start=1,
    ):

        print(
            f"{rank}. "
            f"{prediction['class']:<18}"
            f"{prediction['confidence']*100:6.2f}%"
        )


# =========================================
# Predict Single Image
# =========================================

def predict_single_image(
    model,
    image_batch,
):
    """
    Perform complete prediction for one image.

    Returns
    -------
    dict
        Prediction results including:
        - predicted class
        - confidence
        - probability vector
        - top predictions
    """

    probabilities = predict_probabilities(
        model,
        image_batch,
    )

    (
        predicted_index,
        predicted_class,
        confidence,
    ) = get_predicted_class(
        probabilities,
    )

    top_predictions = get_top_predictions(
        probabilities,
        top_k=5,
    )

    return {
        "predicted_index": predicted_index,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities,
        "top_predictions": top_predictions,
    }


# =========================================
# Validation
# =========================================

def validate_prediction_pipeline():
    """
    Validate model loading.
    """

    print("=" * 70)
    print("RECYCLEVISION PREDICTION UTILITIES VALIDATION")
    print("=" * 70)

    model = load_prediction_model()

    print()

    print(
        f"Model Name     : {model.name}"
    )

    print(
        f"Input Shape    : {model.input_shape}"
    )

    print(
        f"Output Shape   : {model.output_shape}"
    )

    print(
        f"Classes        : {len(CLASS_NAMES)}"
    )

    print()

    print("Validation Status : PASSED")

    print("=" * 70)


# =========================================
# Main
# =========================================

def main():

    validate_prediction_pipeline()


if __name__ == "__main__":
    main()