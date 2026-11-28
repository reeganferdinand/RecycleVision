"""
=========================================
Module Name : 2_Single_Image_Prediction.py

Purpose:
Single image prediction page for
RecycleVision.

Project:
RecycleVision
=========================================
"""

import streamlit as st

from utils.prediction import (
    upload_image,
    display_uploaded_image,
    predict_uploaded_image,
    display_prediction_card,
    display_top_predictions,
    prediction_download_button,
)

# =========================================
# Header
# =========================================

st.title(
    "📷 Single Image Prediction"
)

st.markdown(
    """
Upload a single garbage image to
predict its waste category using the
trained EfficientNetB0 Fine-Tuned model.
"""
)

st.markdown("---")

# =========================================
# Upload Image
# =========================================

uploaded_file = upload_image()

# =========================================
# Prediction
# =========================================

if uploaded_file is not None:

    left_column, right_column = st.columns(
        [1, 1]
    )

    with left_column:

        st.subheader(
            "🖼️ Uploaded Image"
        )

        display_uploaded_image(
            uploaded_file
        )

    with right_column:

        st.subheader(
            "🔍 Prediction"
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

    st.markdown("---")

    prediction_dataframe = (
        display_top_predictions(
            prediction
        )
    )

    prediction_download_button(
        prediction_dataframe
    )

else:

    st.info(
        "📷 Upload an image to begin prediction."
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