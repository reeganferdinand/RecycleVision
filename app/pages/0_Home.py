"""
=========================================
Module Name : 0_Home.py

Purpose:
Home page for the RecycleVision
Streamlit application.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

import streamlit as st


# =========================================
# Header
# =========================================

st.title(
    "♻️ RecycleVision"
)

st.subheader(
    "Garbage Image Classification Using Deep Learning"
)

st.markdown("---")

# =========================================
# Welcome
# =========================================

st.markdown(
    """
Welcome to **RecycleVision**, an AI-powered image classification
application developed using Deep Learning.

The application automatically classifies garbage into one of
twelve recyclable waste categories using a Fine-Tuned
EfficientNetB0 model.

Navigate using the sidebar to explore the different
modules of the application.
"""
)

st.markdown("---")


# =========================================
# Best Model
# =========================================

st.header(
    "🏆 Best Performing Model"
)

metric1, metric2, metric3 = st.columns(3)

metric1.metric(
    "🤖 Model",
    "EfficientNetB0 (FT)",
)

metric2.metric(
    "🎯 Test Accuracy",
    "96.99%",
)

metric3.metric(
    "🧠 Macro F1 Score",
    "0.9620",
)

st.markdown("---")


# =========================================
# Application Features
# =========================================

st.header(
    "🚀 Application Features"
)

col1, col2 = st.columns(2)

with col1:

    st.success(
        "📷 Single Image Prediction"
    )

    st.success(
        "🖼️ Multiple Image Prediction"
    )

    st.success(
        "📁 Folder Prediction"
    )

with col2:

    st.success(
        "📊 Dashboard"
    )

    st.success(
        "📈 Model Comparison"
    )

    st.success(
        "📋 Prediction Reports"
    )

st.markdown("---")


# =========================================
# Supported Categories
# =========================================

st.header(
    "♻️ Supported Waste Categories"
)

categories = [

    "🔋 Battery",

    "🌿 Biological",

    "🟤 Brown Glass",

    "📦 Cardboard",

    "👕 Clothes",

    "🟢 Green Glass",

    "⚙️ Metal",

    "📄 Paper",

    "🧴 Plastic",

    "👟 Shoes",

    "🗑️ Trash",

    "⚪ White Glass",

]

cols = st.columns(4)

for index, category in enumerate(categories):

    with cols[index % 4]:

        st.info(category)

st.markdown("---")


# =========================================
# Project Highlights
# =========================================

st.header(
    "📌 Project Highlights"
)

st.markdown(
    """
- Deep Learning Image Classification

- Custom CNN, MobileNetV2 and EfficientNetB0 models

- Transfer Learning and Fine-Tuning

- 12 Garbage Categories

- Automatic Folder Prediction

- Model Comparison Dashboard

- Confidence Analysis

- Per-Class Accuracy Evaluation

- Confusion Matrix Visualization

- Low Confidence Prediction Detection

- Streamlit Interactive Application
"""
)

st.markdown("---")


# =========================================
# Workflow
# =========================================

st.header(
    "🔄 Application Workflow"
)

st.markdown(
    """
1. Upload image(s)

2. Model preprocessing

3. EfficientNetB0 inference

4. Prediction probabilities

5. Top-5 predictions

6. Confidence calculation

7. Result visualization

8. Report generation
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