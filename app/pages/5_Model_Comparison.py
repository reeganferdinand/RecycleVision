"""
=========================================
Module Name : 5_Model_Comparison.py

Purpose:
Model comparison page for
RecycleVision.

Project:
RecycleVision
=========================================
"""

import pandas as pd
import streamlit as st
import plotly.express as px

# =========================================
# Header
# =========================================

st.title(
    "📊 Model Comparison"
)

st.markdown(
    """
    Compare the performance of all trained
    deep learning models using evaluation
    metrics and interactive visualizations.
    """
)

st.markdown("---")

# =========================================
# Load Model Comparison Data
# =========================================

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

MODEL_COMPARISON_FILE = (
    Path("reports/metrics/model_comparison.csv")
    if Path("reports/metrics/model_comparison.csv").exists()
    else BASE_DIR / "reports" / "metrics" / "model_comparison.csv"
)

model_dataframe = pd.read_csv(
    MODEL_COMPARISON_FILE
)

# =========================================
# Display Model Names
# =========================================

model_dataframe["Display Model"] = (
    model_dataframe["Model"].replace({
        "EfficientNetB0 Fine-Tuned": "EfficientNetB0 (FT)",
        "MobileNetV2 Fine-Tuned": "MobileNetV2 (FT)"
    })
)

# =========================================
# Validation
# =========================================

if model_dataframe.empty:

    st.error(
        "Model comparison data not found."
    )

    st.stop()

# =========================================
# KPI Cards
# =========================================

best_model = (
    model_dataframe.iloc[0]
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "🏆 Best Model",
    best_model["Display Model"],
)

col2.metric(
    "🎯 Best Accuracy",
    f"{best_model['Test Accuracy']:.2f}%",
)

col3.metric(
    "📉 Lowest Loss",
    f"{best_model['Test Loss']:.4f}",
)

col4.metric(
    "🤖 Models Compared",
    len(model_dataframe),
)

# =========================================
# Model Ranking
# =========================================

st.markdown("---")

st.subheader(
    "🏅 Model Ranking"
)

ranking_columns = [

    "Rank",

    "Model",

    "Test Accuracy",

    "Test Loss",

    "Macro F1",

    "Weighted F1",

]

st.dataframe(

    model_dataframe[
        ranking_columns
    ],

    use_container_width=True,

    hide_index=True,

)

# =========================================
# Model Performance Charts
# =========================================

st.markdown("---")

left_column, right_column = st.columns(
    2
)

# =========================================
# Test Accuracy Comparison
# =========================================

with left_column:

    st.subheader(
        "📊 Test Accuracy"
    )

    model_dataframe["Accuracy Label"] = (
        model_dataframe["Test Accuracy"]
        .round(2)
    )

    accuracy_chart = px.bar(

        model_dataframe,

        x="Test Accuracy",

        y="Model",

        orientation="h",

        text="Accuracy Label",

        color_discrete_sequence=[
            "#4C9BE8"
        ],

    )

    accuracy_chart.update_traces(

        texttemplate="%{text}%",

        textposition="outside",

    )

    accuracy_chart.update_layout(

        xaxis_title="Accuracy (%)",

        yaxis_title="",

        xaxis=dict(
            range=[0, 100]
        ),

        height=420,

        margin=dict(
            l=80,
            r=20,
            t=20,
            b=20,
        ),

        yaxis=dict(
            categoryorder="total ascending"
        ),

        showlegend=False,

    )

    st.plotly_chart(

        accuracy_chart,

        use_container_width=True,

    )

# =========================================
# Test Loss Comparison
# =========================================

with right_column:

    st.subheader(
        "📉 Test Loss"
    )

    model_dataframe["Loss Label"] = (
        model_dataframe["Test Loss"]
        .round(4)
    )

    loss_chart = px.bar(

        model_dataframe,

        x="Test Loss",

        y="Model",

        orientation="h",

        text="Loss Label",

        color_discrete_sequence=[
            "#FF8C42"
        ],

    )

    loss_chart.update_traces(

        texttemplate="%{text}",

        textposition="outside",

    )

    loss_chart.update_layout(

        xaxis_title="Loss",

        yaxis_title="",

        xaxis=dict(
            range=[0, 1]
        ),

        height=420,

        margin=dict(
            l=80,
            r=20,
            t=20,
            b=20,
        ),

        yaxis=dict(
            categoryorder="total descending"
        ),

        showlegend=False,

    )

    st.plotly_chart(

        loss_chart,

        use_container_width=True,

    )

st.markdown("---")

left_column, right_column = st.columns(2)

# =========================================
# Precision vs Recall vs F1
# =========================================

with left_column:

    st.subheader(
        "📈 Precision vs Recall vs F1"
    )

    metrics_dataframe = pd.melt(

        model_dataframe,

        id_vars=[
            "Model"
        ],

        value_vars=[

            "Macro Precision",

            "Macro Recall",

            "Macro F1",

        ],

        var_name="Metric",

        value_name="Score",

    )

    metrics_chart = px.bar(

        metrics_dataframe,

        x="Model",

        y="Score",

        color="Metric",

        barmode="group",

        color_discrete_sequence=[

            "#4C9BE8",

            "#2ECC71",

            "#F39C12",

        ],

    )

    metrics_chart.update_layout(

        yaxis_title="Score",

        xaxis_title="",

        xaxis=dict(

            tickangle=-25,

        ),

        yaxis=dict(

            range=[0, 1]

        ),

        height=420,

        margin=dict(

            l=80,

            r=20,

            t=20,

            b=20,

        ),

        legend_title="Metric",

    )

    st.plotly_chart(

        metrics_chart,

        use_container_width=True,

    )

# =========================================
# Correct vs Incorrect Predictions
# =========================================

with right_column:

    st.subheader(
        "✅ Correct vs Incorrect"
    )

    prediction_dataframe = pd.melt(

        model_dataframe,

        id_vars=[
            "Model"
        ],

        value_vars=[

            "Correct Predictions",

            "Incorrect Predictions",

        ],

        var_name="Prediction",

        value_name="Count",

    )

    prediction_chart = px.bar(

        prediction_dataframe,

        x="Model",

        y="Count",

        color="Prediction",

        barmode="stack",

        text="Count",

        color_discrete_sequence=[

            "#2ECC71",

            "#E74C3C",

        ],

    )

    prediction_chart.update_traces(

        textposition="inside",

    )

    prediction_chart.update_layout(

    xaxis_title="",

    yaxis_title="Predictions",

    height=420,

    margin=dict(

        l=80,

        r=20,

        t=20,

        b=20,

    ),

    legend_title="",

    legend=dict(

        orientation="h",

        yanchor="bottom",

        y=1.02,

        xanchor="center",

        x=0.5,

    ),

    )

    st.plotly_chart(

        prediction_chart,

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