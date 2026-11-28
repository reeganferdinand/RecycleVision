# ♻️ RecycleVision

<p align="center">

![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange?style=for-the-badge&logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-3.15-red?style=for-the-badge&logo=keras)
![Streamlit](https://img.shields.io/badge/Streamlit-1.60-ff4b4b?style=for-the-badge&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

</p>

<p align="center">
A Deep Learning-based Garbage Image Classification System using TensorFlow, Transfer Learning, and Streamlit.
</p>

---

# 📌 Project Overview

RecycleVision is an end-to-end **Deep Learning** application that automatically classifies garbage images into **12 recyclable waste categories** using Convolutional Neural Networks (CNNs) and Transfer Learning.

The project demonstrates the complete machine learning lifecycle, from dataset analysis and preprocessing to model development, evaluation, deployment, and visualization through an interactive Streamlit application.

Several deep learning models were trained and evaluated before selecting the final production model. The deployed application allows users to classify garbage images individually, in batches, or from an entire folder while providing confidence scores and detailed prediction summaries.

---

# 🎯 Objectives

The primary objectives of RecycleVision are to:

- Develop an accurate garbage image classification model.
- Compare multiple deep learning architectures.
- Evaluate Transfer Learning against a custom CNN.
- Deploy the best-performing model using Streamlit.
- Provide an intuitive interface for image prediction.
- Support efficient waste segregation through AI.

---

# 🚀 Features

### 🤖 Deep Learning

- Custom CNN implementation
- MobileNetV2
- MobileNetV2 Fine-Tuned
- EfficientNetB0
- EfficientNetB0 Fine-Tuned

### 📷 Prediction Modules

- Single Image Prediction
- Multiple Image Prediction
- Folder Prediction
- Prediction Confidence Scores
- Top Prediction Probabilities

### 📊 Analytics

- Model Comparison Dashboard
- Model Ranking
- Per-Class Accuracy
- Confidence Analysis
- Correct vs Incorrect Predictions
- Performance Metrics

### 💻 User Interface

- Interactive Streamlit Dashboard
- Responsive Layout
- KPI Cards
- Interactive Plotly Charts
- Download Prediction Reports

---

# 📂 Dataset

The project uses a garbage image classification dataset containing **12 recyclable waste categories**.

| Attribute | Value |
|------------|-------|
| Total Images | ~15,150 |
| Number of Classes | 12 |
| Image Size | 224 × 224 |
| Train/Test Split | 80% / 20% |

### Waste Categories

| Category | Category |
|-----------|-----------|
| 🔋 Battery | 🌿 Biological |
| 🟤 Brown Glass | 📦 Cardboard |
| 👕 Clothes | 🟢 Green Glass |
| ⚙️ Metal | 📄 Paper |
| 🧴 Plastic | 👟 Shoes |
| 🗑️ Trash | ⚪ White Glass |

---

# 🧠 Deep Learning Models

The following models were developed and evaluated during this project.

| Model | Technique |
|--------|-----------|
| Custom CNN | Convolutional Neural Network |
| MobileNetV2 | Transfer Learning |
| MobileNetV2 Fine-Tuned | Fine-Tuning |
| EfficientNetB0 | Transfer Learning |
| EfficientNetB0 Fine-Tuned | Fine-Tuning |

Each model was evaluated using:

- Test Accuracy
- Test Loss
- Precision
- Recall
- Macro F1 Score
- Weighted F1 Score
- Per-Class Accuracy

---

# 🏆 Best Performing Model

After evaluating all models, **EfficientNetB0 Fine-Tuned** achieved the best overall performance.

| Metric | Value |
|---------|------:|
| Model | EfficientNetB0 Fine-Tuned |
| Test Accuracy | 96.99% |
| Test Loss | 0.1112 |
| Macro F1 Score | 0.9620 |
| Weighted F1 Score | 0.9700 |

The model was selected for deployment in the Streamlit application due to its superior classification performance and generalization capability.

---

# 📊 Performance Highlights

- ✅ Five Deep Learning models evaluated
- ✅ Transfer Learning implementation
- ✅ Fine-Tuning of pre-trained architectures
- ✅ Interactive Streamlit deployment
- ✅ Confidence-based prediction analysis
- ✅ Model comparison dashboard
- ✅ Batch image prediction support
- ✅ Folder-level prediction support
- ✅ Performance visualization using Plotly
- ✅ Automated prediction report generation

---

# 📱 Streamlit Application

The deployed application consists of the following pages:

| Page | Description |
|------|-------------|
| 🏠 Home | Project overview and supported categories |
| 📊 Dashboard | Model performance and evaluation metrics |
| 📷 Single Image Prediction | Predict one garbage image |
| 🖼️ Multiple Image Prediction | Predict multiple uploaded images |
| 🗂️ Folder Prediction | Predict all supported images in a folder |
| 📈 Model Comparison | Compare all trained models |
| 📘 Project Information | Dataset, technologies, and project details |

# 📸 Application Screenshots

The Streamlit application provides an intuitive interface for garbage image classification and model evaluation.

## 🏠 Home Page

Displays an overview of the project, supported waste categories, application workflow, and key project highlights.

> *Insert Screenshot Here*

---

## 📊 Dashboard

Provides a consolidated view of model performance including:

- Best Performing Model
- Model Ranking
- Model Performance Metrics
- Per-Class Accuracy
- Confidence Summary

> *Insert Screenshot Here*

---

## 📷 Single Image Prediction

Predict the waste category of a single uploaded image.

Features:

- Image Preview
- Predicted Class
- Confidence Score
- Top Prediction Probabilities
- CSV Download

> *Insert Screenshot Here*

---

## 🖼️ Multiple Image Prediction

Upload and classify multiple images simultaneously.

Features:

- Batch Prediction
- Prediction Summary
- Average Confidence
- Most Common Prediction
- Download Results

> *Insert Screenshot Here*

---

## 🗂️ Folder Prediction

Predict all supported images within a selected folder.

Features:

- Folder Selection
- Batch Processing
- Prediction Summary
- CSV Export
- Confidence Statistics

> *Insert Screenshot Here*

---

## 📈 Model Comparison

Compare the performance of all trained deep learning models using interactive Plotly visualizations.

Includes:

- Model Ranking
- Accuracy Comparison
- Loss Comparison
- Precision vs Recall vs F1
- Correct vs Incorrect Predictions

> *Insert Screenshot Here*

---

## 📘 Project Information

Summarizes:

- Project Overview
- Dataset Information
- Technologies Used
- Models Evaluated
- Best Performing Model
- Future Enhancements

> *Insert Screenshot Here*

---

# 📂 Project Structure

```text
RecycleVision
│
├── app
│   ├── pages
│   │   ├── 0_Home.py
│   │   ├── 1_Dashboard.py
│   │   ├── 2_Single_Image_Prediction.py
│   │   ├── 3_Multiple_Image_Prediction.py
│   │   ├── 4_Folder_Prediction.py
│   │   ├── 5_Model_Comparison.py
│   │   └── 6_Project_Information.py
│   │
│   └── streamlit_app.py
│
├── data
│   ├── processed
│   ├── raw
│   └── split
│
├── reports
│   ├── figures
│   ├── metrics
│   └── predictions
│
├── saved_models
│
├── src
│   ├── data
│   ├── evaluation
│   ├── prediction
│   ├── preprocessing
│   ├── training
│   └── visualization
│
├── utils
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# ⚙️ Installation

## 1️⃣ Clone the Repository

```bash
git clone https://github.com/<your-username>/RecycleVision.git

cd RecycleVision
```

---

## 2️⃣ Create a Virtual Environment

```bash
python -m venv venv
```

---

## 3️⃣ Activate the Environment

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

---

## 4️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Application

Launch the Streamlit application:

```bash
streamlit run app/streamlit_app.py
```

The application will open automatically in your default web browser.

---

# 🛠️ Technologies Used

## Programming Language

- Python 3.12

---

## Deep Learning

- TensorFlow
- Keras
- Transfer Learning
- Fine-Tuning

---

## Data Processing

- NumPy
- Pandas

---

## Data Visualization

- Matplotlib
- Plotly

---

## Deployment

- Streamlit

---

## Image Processing

- Pillow

---

# 🔄 Project Workflow

```text
Dataset
    │
    ▼
Dataset Inspection
    │
    ▼
Data Preprocessing
    │
    ▼
Data Augmentation
    │
    ▼
Model Training
    │
    ▼
Model Evaluation
    │
    ▼
Model Comparison
    │
    ▼
Best Model Selection
    │
    ▼
Streamlit Deployment
    │
    ▼
Image Prediction
```

---

# 📦 Python Dependencies

Install all required packages using:

```bash
pip install -r requirements.txt
```

The project primarily uses:

- TensorFlow
- Keras
- Streamlit
- NumPy
- Pandas
- Matplotlib
- Plotly
- Scikit-learn
- Pillow

---

# 📈 Results Summary

The performance of all trained models was evaluated using multiple classification metrics.

| Model | Accuracy (%) | Status |
|--------|-------------:|--------|
| Custom CNN | 68.99 | Baseline |
| MobileNetV2 | 93.38 | Transfer Learning |
| MobileNetV2 Fine-Tuned | 95.62 | Fine-Tuned |
| EfficientNetB0 | 96.09 | Transfer Learning |
| **EfficientNetB0 Fine-Tuned** | **96.99** | ⭐ Best Model |

The **EfficientNetB0 Fine-Tuned** model achieved the highest performance across all evaluation metrics and was selected for deployment in the Streamlit application.

---

# 📊 Evaluation Metrics

The models were evaluated using the following metrics:

- Test Accuracy
- Test Loss
- Precision
- Recall
- Macro F1 Score
- Weighted F1 Score
- Per-Class Accuracy
- Confidence Distribution
- Correct vs Incorrect Predictions

These metrics provide a comprehensive assessment of model performance and generalization capability.

---

# 🚀 Future Enhancements

Potential improvements for future versions include:

- 📹 Real-time webcam prediction
- 🎥 Video-based waste classification
- 📱 Mobile application deployment
- ☁️ Cloud deployment
- 🌐 REST API integration
- 🧠 Explainable AI using Grad-CAM
- 📊 Real-time analytics dashboard
- ♻️ Additional recyclable waste categories
- 🗂️ Larger and more diverse training dataset
- ⚡ Model optimization for edge devices

---

# 🎓 Learning Outcomes

This project provided hands-on experience with:

- Deep Learning using TensorFlow and Keras
- Transfer Learning
- Fine-Tuning Pre-trained Models
- Image Classification
- Data Preprocessing
- Data Augmentation
- Model Evaluation
- Streamlit Application Development
- Interactive Data Visualization
- Software Project Organization
- GitHub Project Documentation

## Dataset

The project uses a garbage image classification dataset containing
15,150 images across 12 waste categories.

Due to GitHub repository size limitations, the dataset is not included
in this repository.

Download the dataset from:
<dataset link>

After downloading, place it in:

data/raw/garbage_classification/

---

# 👩‍💻 Developer

**Harini Devarajan**

AI • Deep Learning • Computer Vision • Python

### Skills Demonstrated

- Deep Learning
- TensorFlow
- Keras
- Transfer Learning
- Streamlit
- Machine Learning
- Data Visualization
- Python Programming

---

# 🙏 Acknowledgements

Special thanks to the open-source community and the developers of the following libraries and frameworks:

- TensorFlow
- Keras
- Streamlit
- Plotly
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow

---

# 📜 License

This project is licensed under the **MIT License**.

See the `LICENSE` file for more information.

---

# ⭐ Repository Highlights

- End-to-End Deep Learning Project
- Production-Ready Streamlit Application
- Transfer Learning & Fine-Tuning
- Interactive Performance Dashboard
- Comprehensive Model Evaluation
- Modular Project Architecture
- Clean and Well-Documented Codebase
- GitHub Portfolio Ready

---

## 📬 Contact

If you have any questions, suggestions, or feedback regarding this project, feel free to connect.

---

<p align="center">

### ⭐ If you found this project useful, consider giving it a star on GitHub!

**Thank you for visiting RecycleVision! ♻️**

</p>