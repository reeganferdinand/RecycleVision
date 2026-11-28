"""
=========================================
Module Name : 1_Dashboard.py

Purpose:
RecycleVision Dashboard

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

from utils.data_loader import (
    load_model_comparison,
    load_model_ranking,
    load_per_class_accuracy,
    load_confidence_summary,
)

# =========================================
# Load Data
# =========================================

comparison_df = load_model_comparison()

ranking_df = load_model_ranking()

per_class_df = load_per_class_accuracy()

confidence_df = load_confidence_summary()

if comparison_df is None:

    st.error(
        "model_comparison.csv not found."
    )

    st.stop()

comparison_df["Display Model"] = comparison_df["Model"].replace({

    "EfficientNetB0 Fine-Tuned": "EfficientNetB0 (FT)",

    "MobileNetV2 Fine-Tuned": "MobileNetV2 (FT)",

})

# =========================================
# Page Title
# =========================================

st.title(
    "📊 Dashboard"
)

st.markdown(
    """
    Explore model performance,
    evaluation metrics, and prediction
    statistics through interactive dashboards.
    """
)

st.markdown("---")


# =========================================
# Best Model
# =========================================

best_model = comparison_df.sort_values(
    by="Test Accuracy",
    ascending=False
).iloc[0]

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "🏆 Best Model",
    best_model["Display Model"],
)

col2.metric(
    "🎯 Test Accuracy",
    f"{best_model['Test Accuracy']:.2f}%"
)

col3.metric(
    "🧠 Macro F1",
    f"{best_model['Macro F1']:.4f}"
)

col4.metric(
    "🤖 Models Compared",
    len(comparison_df),
)

st.markdown("---")

# =========================================
# Model Ranking
# =========================================

st.subheader(
    "🏆 Model Ranking"
)

st.dataframe(
    ranking_df,
    use_container_width=True,
)

st.markdown("---")

# =========================================
# Model Performance
# =========================================

st.subheader(
    "📈 Model Performance"
)

dashboard_columns = [

    "Rank",

    "Model",

    "Test Accuracy",

    "Test Loss",

    "Macro F1",

    "Weighted F1",

    "Correct Predictions",

    "Incorrect Predictions",

]

st.dataframe(

    comparison_df[
        dashboard_columns
    ],

    use_container_width=True,

    hide_index=True,

)

st.markdown("---")

# =========================================
# Per-Class Accuracy
# =========================================

if per_class_df is not None:

    st.subheader(
        "🎯 Per-Class Accuracy"
    )

    st.dataframe(
        per_class_df,
        use_container_width=True,
    )

    st.markdown("---")

# =========================================
# Confidence Summary
# =========================================

if confidence_df is not None:

    st.subheader(
        "📌 Confidence Summary"
    )

    st.dataframe(
        confidence_df,
        use_container_width=True,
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