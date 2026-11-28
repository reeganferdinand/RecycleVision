"""
=========================================
Module Name : streamlit_app.py

Purpose:
RecycleVision Streamlit
Application Configuration.

Project:
RecycleVision
=========================================
"""

from pathlib import Path
import sys

# =========================================
# Add Project Root to Python Path
# =========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

# =========================================
# Import Streamlit
# =========================================

import streamlit as st

# =========================================
# Page Configuration
# =========================================

st.set_page_config(
    page_title="RecycleVision",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================
# Sidebar
# =========================================

st.sidebar.title(
    "♻️ RecycleVision"
)

st.sidebar.markdown(
    """
### AI Garbage Image Classification

Built using:

• TensorFlow
• Keras
• Streamlit
• Plotly
• Python

**Best Model**

🏆 EfficientNetB0 (FT)
"""
)

st.sidebar.markdown("---")

st.sidebar.success(
    "Select a page from the navigation menu."
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Version 1.0"
)

st.sidebar.caption(
    "© 2026 Harini Devarajan"
)

# =========================================
# Home Message
# =========================================

st.title("♻️ RecycleVision")

st.subheader(
    "Garbage Image Classification Using Deep Learning"
)

st.markdown("---")

st.markdown(
    """
Welcome to **RecycleVision**.

Use the navigation menu on the left to access:

- 🏠 Home
- 📊 Dashboard
- 📷 Single Image Prediction
- 🖼️ Multiple Image Prediction
- 📁 Folder Prediction
- 📈 Model Comparison
- ℹ️ Project Information
"""
)

st.markdown("---")

st.info(
    "Choose a page from the sidebar to begin."
)