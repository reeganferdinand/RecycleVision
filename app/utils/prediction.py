"""
=========================================
Module Name : prediction.py

Purpose:
Streamlit prediction utilities for the
RecycleVision application.

Project:
RecycleVision
=========================================
"""

from tkinter import Tk
from tkinter import filedialog
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    from src.prediction.prediction_service import (
        load_model,
        predict_image,
    )
except Exception:
    load_model = None
    predict_image = None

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
# Load Model
# =========================================

@st.cache_resource
def get_prediction_model():
    """
    Load the prediction model.

    The model is cached so it is loaded
    only once during the Streamlit session.
    """
    if load_model is None:
        st.error("TensorFlow is required for predictions.")
        return None
    try:
        return load_model()
    except Exception as e:
        st.error(f"Prediction model not available: {e}")
        return None

# =========================================
# Upload Image
# =========================================

def upload_image():
    """
    Display image uploader.
    """

    uploaded_file = st.file_uploader(

        "📤 Upload Image",

        type=[
            "jpg",
            "jpeg",
            "png",
            "bmp",
            "webp",
        ],

    )

    return uploaded_file

# =========================================
# Upload Multiple Images
# =========================================

def upload_multiple_images():
    """
    Display multiple image uploader.
    """

    uploaded_files = st.file_uploader(

        "🖼️ Upload Images",

        type=[

            "jpg",

            "jpeg",

            "png",

            "bmp",

            "webp",

        ],

        accept_multiple_files=True,

    )

    return uploaded_files

# =========================================

# Select Folder

# =========================================

def select_folder():
    """
    Open a folder selection dialog.
    """

    root = Tk()

    root.withdraw()

    root.attributes(
        "-topmost",
        True,
    )

    folder_path = filedialog.askdirectory(
        title="Select Image Folder"
    )

    root.destroy()

    return folder_path

# =========================================

# Load Images From Folder

# =========================================

def load_images_from_folder(
    folder_path,
):
    """
    Load all supported images
    from the selected folder.
    """

    supported_extensions = {

        ".jpg",

        ".jpeg",

        ".png",

        ".bmp",

        ".webp",

    }

    image_paths = []

    for file in Path(
        folder_path
    ).iterdir():

        if (

            file.is_file()

            and

            file.suffix.lower()

            in supported_extensions

        ):

            image_paths.append(
                file
            )

    return sorted(
        image_paths
    )

# =========================================
# Display Image
# =========================================

def display_uploaded_image(
    uploaded_file,
):
    """
    Display uploaded image.
    """

    st.image(

        uploaded_file,

        caption="Uploaded Image",

        use_container_width=True,

    )

# =========================================
# Save Uploaded Image
# =========================================

def save_uploaded_image(
    uploaded_file,
):
    """
    Save uploaded image temporarily.
    """

    temp_dir = Path(
        "temp"
    )

    temp_dir.mkdir(
        exist_ok=True,
    )

    image_path = (
        temp_dir
        / uploaded_file.name
    )

    with open(
        image_path,
        "wb",
    ) as file:

        file.write(
            uploaded_file.getbuffer()
        )

    return image_path

# =========================================
# Predict Uploaded Image
# =========================================

def predict_uploaded_image(
    uploaded_file,
):
    """
    Predict uploaded image.
    """

    image_path = save_uploaded_image(
        uploaded_file
    )

    model = get_prediction_model()

    prediction = predict_image(

        image_path,

        model=model,

    )

    return prediction

# =========================================
# Display Prediction
# =========================================

def display_prediction_card(
    prediction,
):
    """
    Display prediction result.
    """

    st.success(
        "Prediction Completed"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(

            "🏷️ Predicted Class",

            prediction[
                "predicted_class"
            ],

        )

    with col2:

        st.metric(

            "🎯 Confidence",

            f"{prediction['confidence_percent']:.2f}%",

        )

# =========================================
# Display Top Predictions
# =========================================

def display_top_predictions(
    prediction,
):
    """
    Display Top-K predictions.
    """

    dataframe = pd.DataFrame(

        prediction[
            "top_predictions"
        ]

    )

    dataframe[
        "confidence"
    ] *= 100

    dataframe.rename(

        columns={

            "class":
                "Class",

            "confidence":
                "Confidence (%)",

        },

        inplace=True,

    )

    st.subheader(
        "🏆 Top Predictions"
    )

    st.dataframe(

        dataframe,

        use_container_width=True,

    )

    return dataframe

# =========================================
# Download CSV
# =========================================

def prediction_download_button(
    dataframe,
):
    """
    Download prediction CSV.
    """

    csv = dataframe.to_csv(
        index=False,
    )

    st.download_button(

        label="Download Prediction CSV",

        data=csv,

        file_name="prediction.csv",

        mime="text/csv",

    )

# =========================================
# Download Multiple Prediction CSV
# =========================================

def multiple_prediction_download_button(
    dataframe,
):
    """
    Download multiple prediction
    results.
    """

    csv = dataframe.to_csv(
        index=False,
    )

    st.download_button(

        label="Download Prediction Results",

        data=csv,

        file_name="multiple_predictions.csv",

        mime="text/csv",

    )

# =========================================
# Validation
# =========================================

def validate_prediction_utils():
    """
    Validate utilities.
    """

    st.write(
        "Prediction utilities loaded successfully."
    )