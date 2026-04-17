import streamlit as st
from PIL import Image
import pandas as pd
import os
import torch
import json

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.models.model_router import ModelRouter
from app.utils.preprocessing import preprocess_image

st.set_page_config(page_title="Multi-Model AI Dashboard", layout="wide")

st.title("🧠 Multi-Model AI Dashboard")

# 🔥 LOAD MODELS ONLY ONCE
@st.cache_resource
def load_router():
    return ModelRouter()

router = load_router()

# Sidebar
option = st.sidebar.selectbox(
    "Select View",
    [
        "Prediction",
        "Confusion Matrix",
        "Loss Graph",
        "Classification Report",
        "Model Info",
        "Final Comparison",
        "Feature Visualization",
        "Loss Comparison"
    ]
)

# ------------------ 1. PREDICTION ------------------
if option == "Prediction":
    st.subheader("📸 Upload Image")

    uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", width=200)

        col1, col2 = st.columns(2)

        # 🔹 Single model prediction
        with col1:
            st.write("### Single Model")

            model_name = st.selectbox(
                "Choose Model",
                ["alexnet", "vgg", "googlenet", "ann"]
            )

            if st.button("Predict Single"):
                with st.spinner("Predicting..."):
                    tensor = preprocess_image(image)

                    model = router.models[model_name]
                    output = model(tensor)

                    pred = torch.argmax(output, dim=1).item()

                    st.success(f"Prediction: {pred}")

        # 🔹 All model prediction
        with col2:
            st.write("### All Models")

            if st.button("Predict All"):
                with st.spinner("Running all models..."):
                    tensor = preprocess_image(image)

                    results = {}

                    for name, model in router.models.items():
                        output = model(tensor)
                        prob = torch.softmax(output, dim=1)

                        pred = torch.argmax(prob, dim=1).item()
                        conf = prob[0][pred].item()

                        results[name] = (pred, conf)

                    for model, (pred, conf) in results.items():
                        st.write(
                            f"{model.upper()} → {pred} "
                            f"(Confidence: {conf*100:.2f}%)"
                        )

# ------------------ 2. CONFUSION MATRIX ------------------
elif option == "Confusion Matrix":
    st.subheader("📊 Confusion Matrices")

    models = ["alexnet", "vgg", "googlenet", "ann"]

    for model in models:
        path = f"metrics/{model}_confusion.png"

        if os.path.exists(path):
            st.write(f"### {model.upper()}")
            st.image(path)
        else:
            st.warning(f"{model} confusion matrix not found")

# ------------------ 3. LOSS GRAPH ------------------
elif option == "Loss Graph":
    st.subheader("📉 Loss Curves")

    models = ["alexnet", "vgg", "googlenet", "ann"]

    for model in models:
        path = f"metrics/{model}_loss.png"

        if os.path.exists(path):
            st.write(f"### {model.upper()}")
            st.image(path)
        else:
            st.warning(f"{model} loss graph not found")

# ------------------ 4. CLASSIFICATION REPORT ------------------
elif option == "Classification Report":
    st.subheader("📄 Classification Reports")

    models = ["alexnet", "vgg", "googlenet", "ann"]

    for model in models:
        path = f"metrics/{model}_report.txt"

        st.write(f"### {model.upper()}")

        if os.path.exists(path):
            with open(path, "r") as f:
                st.text(f.read())
        else:
            st.warning(f"{model} report not found")

# ------------------ 5. MODEL INFO ------------------
elif option == "Model Info":
    st.subheader("📦 Model Information")

    st.markdown("""
### 🔹 AlexNet
- First deep CNN (ImageNet 2012 winner)
- Uses ReLU + Dropout  
- Moderate depth  

### 🔹 VGG
- Deep architecture (16–19 layers)  
- Uses small 3x3 filters  
- High accuracy but heavy  

### 🔹 GoogLeNet
- Uses Inception modules  
- Multi-scale feature extraction  
- Efficient and lightweight  

### 🔹 ANN
- Fully connected network  
- No spatial understanding  
- Baseline model  
""")

# ------------------ 6. FINAL COMPARISON ------------------
elif option == "Final Comparison":
    st.subheader("📊 Model Comparison")

    try:
        with open("metrics/metrics.json") as f:
            metrics = json.load(f)

        df = pd.DataFrame(metrics).T

        st.write("### Accuracy Comparison")
        st.bar_chart(df["accuracy"])

        st.write("### Full Metrics")
        st.dataframe(df)

    except:
        st.error("Metrics file missing")

# ------------------ 7. FEATURE VISUALIZATION ------------------
elif option == "Feature Visualization":
    st.subheader("🧠 CNN Feature Maps")

    path = "metrics/feature_maps.png"

    if os.path.exists(path):
        st.image(path, caption="Layer-wise Feature Extraction")
    else:
        st.warning("feature_maps.png not found")

# ------------------ 8. LOSS COMPARISON ------------------
elif option == "Loss Comparison":
    st.subheader("📉 Loss Comparison (ANN vs CNN)")

    path = "metrics/loss_comparison.png"

    if os.path.exists(path):
        st.image(path, caption="Model Loss Comparison")
    else:
        st.warning("loss_comparison.png not found")