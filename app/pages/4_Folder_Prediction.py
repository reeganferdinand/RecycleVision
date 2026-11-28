"""
=========================================
Module Name : 4_Folder_Prediction.py

Purpose:
Folder prediction page for
RecycleVision.

Project:
RecycleVision
=========================================
"""

import pandas as pd
import streamlit as st

from utils.prediction import (
    select_folder,
    load_images_from_folder,
    get_prediction_model,
    display_prediction_card,
    multiple_prediction_download_button,
)

from src.prediction.prediction_service import (
    predict_image,
)

# =========================================
# Header
# =========================================

st.title(
    "🗂️ Folder Prediction"
)

st.markdown(
    """
Select a folder containing garbage
images to predict their waste
categories in a single batch using the 
trained EfficientNetB0 Fine-Tuned model.
"""
)

st.markdown("---")

# =========================================
# Select Folder
# =========================================

col1, col2 = st.columns(
    [1, 1]
)

with col1:

    if st.button(
        "📁 Select Folder"
    ):

        st.session_state[
            "selected_folder"
        ] = select_folder()

with col2:

    if st.button(
        "❌ Clear Selection"
    ):

        st.session_state.pop(
            "selected_folder",
            None,
        )

st.caption(
    "📸 Supported image formats inside the selected folder: JPG • JPEG • PNG • BMP • WEBP"
)

folder_path = st.session_state.get(
    "selected_folder",
    None,
)

if folder_path:

    st.success(
        f"Selected Folder: {folder_path}"
    )

    uploaded_files = load_images_from_folder(
        folder_path
    )

else:

    uploaded_files = []

# =========================================
# Predictions
# =========================================

if uploaded_files:

    prediction_results = []

    model = get_prediction_model()

    for index, uploaded_file in enumerate(
        uploaded_files,
        start=1,
    ):

        st.markdown("---")

        st.subheader(
            f"Image {index}"
        )

        left_column, right_column = st.columns(
            [1, 1]
        )

        with left_column:

            st.markdown(
                "#### Uploaded Image"
            )

            st.image(

                str(
                    uploaded_file
                ),

                caption="Uploaded Image",

                use_container_width=True,

            )

        with right_column:

            st.markdown(
                "#### Prediction"
            )

            with st.spinner(
                "Predicting..."
            ):

                prediction = predict_image(

                    uploaded_file,

                    model=model,

                )

            display_prediction_card(
                prediction
            )

        prediction_results.append(

            {

                "Image":
                    uploaded_file.name,

                "Predicted Class":
                    prediction[
                        "predicted_class"
                    ],

                "Confidence (%)":
                    round(

                        prediction[
                            "confidence_percent"
                        ],

                        2,

                    ),

            }

        )

    # =========================================
    # Prediction Results
    # =========================================

    st.markdown("---")

    st.subheader(
        "📋 Prediction Results"
    )

    prediction_dataframe = pd.DataFrame(
        prediction_results
    )

    st.dataframe(

        prediction_dataframe,

        use_container_width=True,

        hide_index=True,

    )

    # =========================================
    # Prediction Summary
    # =========================================

    st.markdown("---")

    st.subheader(
        "📊 Prediction Summary"
    )

    total_images = len(
        prediction_dataframe
    )

    average_confidence = (

        prediction_dataframe[
            "Confidence (%)"
        ].mean()

    )

    most_common_prediction = (

        prediction_dataframe[
            "Predicted Class"
        ]

        .mode()

        .iloc[0]

    )

    col1, col2, col3 = st.columns(
        3
    )

    col1.metric(

        "🖼️ Images Processed",

        total_images,

    )

    col2.metric(

        "🎯 Average Confidence",

        f"{average_confidence:.2f}%",

    )

    col3.metric(

        "🏷️ Most Common Prediction",

        most_common_prediction,

    )

    # =========================================
    # Download Results
    # =========================================

    st.markdown("---")

    multiple_prediction_download_button(
        prediction_dataframe
    )

else:

    st.info(
        "📂 Select a folder to begin prediction."
    )

# =========================================
# Footer
# =========================================

st.markdown("---")

left_column, center_column, right_column = st.columns(
    [1, 2, 1]
)

with left_column:

    st.caption(
        "© 2026 RecycleVision"
    )

with center_column:

    st.caption(
        "Developed using TensorFlow • Streamlit • Python"
    )

with right_column:

    st.caption(
        "Author: Harini Devarajan"
    )