"""
=========================================
Module Name : 3_Multiple_Image_Prediction.py

Purpose:
Multiple image prediction page for
RecycleVision.

Project:
RecycleVision
=========================================
"""

import pandas as pd
import streamlit as st

from utils.prediction import (
    upload_multiple_images,
    display_uploaded_image,
    predict_uploaded_image,
    display_prediction_card,
    multiple_prediction_download_button,
)

# =========================================
# Header
# =========================================

st.title(
    "📚 Multiple Image Prediction"
)

st.markdown(
    """
Upload multiple garbage images to predict 
their waste category using the trained 
EfficientNetB0 Fine-Tuned model.
"""
)

st.markdown("---")

# =========================================
# Upload Images
# =========================================

uploaded_files = upload_multiple_images()

# =========================================
# Predictions
# =========================================

if uploaded_files:

    prediction_results = []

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

            display_uploaded_image(
                uploaded_file
            )

        with right_column:

            st.markdown(
                "#### Prediction"
            )

            with st.spinner(
                "Predicting..."
            ):

                prediction = predict_uploaded_image(
                    uploaded_file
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

    col1, col2, col3 = st.columns(3)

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
        "🖼️ Upload one or more images to begin prediction."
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