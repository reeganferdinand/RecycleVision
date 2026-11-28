"""
=========================================
Module Name : 6_Project_Information.py

Purpose:
Project information page for
RecycleVision.

Project:
RecycleVision
=========================================
"""

from pathlib import Path
import sys

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import streamlit as st
import pandas as pd

from utils.data_loader import (
    load_best_model_summary,
    load_model_comparison
)

best_model = load_best_model_summary()

comparison_df = load_model_comparison()

if comparison_df is None:

    st.error(
        "Model comparison data not found."
    )

    st.stop()

if best_model is not None:

    model_names = {

        "EfficientNetB0 Fine-Tuned": "EfficientNetB0 (FT)",

        "MobileNetV2 Fine-Tuned": "MobileNetV2 (FT)",

    }

    best_model["Model"] = model_names.get(
        best_model["Model"],
        best_model["Model"],
    )

st.title(
    "📘 Project Information"
)

st.markdown(
    """
    Learn more about the RecycleVision project,
    including its objectives, dataset, deep learning
    models, technologies, and future enhancements.
    """
)

st.markdown("---")

# =========================================
# Project Overview
# =========================================

st.subheader(
    "📌 Project Overview"
)

st.write(
    """
    RecycleVision is a deep learning-based image
    classification application designed to classify
    garbage images into **12 recyclable waste
    categories** using transfer learning.

    The application enables users to perform
    predictions on single images, multiple images,
    or entire folders using a trained
    EfficientNetB0 Fine-Tuned model through an
    interactive Streamlit interface.
    """
)

st.markdown("---")

# =========================================
# Problem Statement
# =========================================

st.subheader(
    "🎯 Problem Statement"
)

st.write(
    """
    Proper waste segregation is essential for
    sustainable waste management and recycling.

    Manual identification of garbage categories is
    time-consuming and prone to human error.

    RecycleVision addresses this challenge by
    automatically classifying garbage images using
    deep learning, providing fast and accurate
    predictions for improved waste segregation.
    """
)

st.markdown("---")

# =========================================
# Dataset Information
# =========================================

st.subheader(
    "📂 Dataset Information"
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Images",
    "15,150",
)

col2.metric(
    "Classes",
    "12",
)

col3.metric(
    "Image Size",
    "224 × 224",
)

col4.metric(
    "Train/Test",
    "80 / 20",
)

st.markdown("---")

# =========================================
# Technologies Used
# =========================================

st.subheader(
    "⚙️ Technologies Used"
)

left_column, right_column = st.columns(2)

with left_column:

    st.markdown(
        """
        **Programming**

        • Python

        • TensorFlow

        • Keras

        • Streamlit
        """
    )

with right_column:

    st.markdown(
        """
        **Libraries**

        • Pandas

        • NumPy

        • Plotly

        • Matplotlib
        """
    )

st.markdown("---")

# =========================================
# Models Evaluated
# =========================================

st.subheader(
    "🧠 Models Evaluated"
)

model_table = comparison_df[
    [
        "Model",
        "Test Accuracy",
    ]
].copy()

model_table["Model"] = model_table["Model"].replace({

    "EfficientNetB0 Fine-Tuned": "EfficientNetB0 (FT)",

    "MobileNetV2 Fine-Tuned": "MobileNetV2 (FT)",

})

model_table.rename(

    columns={

        "Test Accuracy": "Accuracy (%)",

    },

    inplace=True,

)

st.dataframe(

    model_table,

    use_container_width=True,

    hide_index=True,

)

# =========================================
# Best Model
# =========================================

st.subheader(
    "🏆 Best Performing Model"
)

if best_model is not None:

    st.markdown(
        f"### {best_model['Model']}"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "🎯 Accuracy",
        f"{float(best_model['Test Accuracy']):.2f}%"
    )

    col2.metric(
        "📉 Test Loss",
        f"{float(best_model['Test Loss']):.4f}"
    )

    col3.metric(
        "🧠 Macro F1",
        f"{float(best_model['Macro F1']):.4f}"
    )

    col4.metric(
        "⚖️ Weighted F1",
        f"{float(best_model['Weighted F1']):.4f}"
    )

else:

    st.warning(
        "Best model summary not found."
    )

# =========================================
# Future Enhancements
# =========================================

st.subheader(
    "🚀 Future Enhancements"
)

st.markdown(
    """
    • Webcam Prediction

    • Video Prediction

    • Mobile Application

    • Cloud Deployment

    • Explainable AI (Grad-CAM)

    • Additional Waste Categories

    • Larger Training Dataset
    """
)

# =========================================
# Application Information
# =========================================

st.subheader(
    "📦 Application Information"
)

col1, col2 = st.columns(2)

with col1:

    st.markdown(
        """
**Version**

1.0.0

**Release Date**

August 2026

**Framework**

Streamlit
"""
    )

with col2:

    st.markdown(
        """
**Programming Language**

Python 3.12

**Deep Learning Framework**

TensorFlow / Keras

**License**

MIT License
"""
    )

# =========================================
# Developer
# =========================================

st.subheader(
    "👩‍💻 Developer"
)

st.success(
    """
### Harini Devarajan

**Developer**

---

**Project**

RecycleVision

Deep Learning Image Classification System

---

**Technology Stack**

• TensorFlow

• Streamlit

• Python

• EfficientNetB0

• Transfer Learning

---

Version 1.0
"""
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