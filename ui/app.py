import streamlit as st
import requests
from PIL import Image
import pandas as pd
import os

API_URL = "http://127.0.0.1:8001"

st.set_page_config(page_title="Multi-Model AI Dashboard", layout="wide")

st.title("🧠 Multi-Model AI Dashboard")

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
        "Feature Visualization",   # ✅ NEW
        "Loss Comparison"          # ✅ NEW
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
                    try:
                        files = {"file": uploaded_file.getvalue()}
                        res = requests.post(f"{API_URL}/predict/{model_name}", files=files)

                        if res.status_code == 200:
                            st.success(f"Prediction: {res.json()['prediction']}")
                        else:
                            st.error("Prediction failed")
                    except:
                        st.error("Backend not running")

        # 🔹 All model prediction
        with col2:
            st.write("### All Models")

            if st.button("Predict All"):
                with st.spinner("Running all models..."):
                    try:
                        files = {"file": uploaded_file.getvalue()}
                        res = requests.post(f"{API_URL}/predict_all", files=files)

                        if res.status_code == 200:
                            results = res.json()

                            for model, data in results.items():
                                st.write(
                                    f"{model.upper()} → {data['prediction']} "
                                    f"(Confidence: {data['confidence']*100:.2f}%)"
                                )
                        else:
                            st.error("Multi-model prediction failed")
                    except:
                        st.error("Backend not running")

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
        res = requests.get(f"{API_URL}/metrics")

        if res.status_code == 200:
            metrics = res.json()
            df = pd.DataFrame(metrics).T

            st.write("### Accuracy Comparison")
            st.bar_chart(df["accuracy"])

            st.write("### Full Metrics")
            st.dataframe(df)

        else:
            st.error("Could not fetch metrics")

    except:
        st.error("Backend not running")

# ------------------ 7. FEATURE VISUALIZATION ------------------
elif option == "Feature Visualization":
    st.subheader("🧠 CNN Feature Maps")

    path = "metrics/feature_maps.png"

    if os.path.exists(path):
        st.image(path, caption="Layer-wise Feature Extraction")
    else:
        st.warning("feature_maps.png not found in metrics folder")

# ------------------ 8. LOSS COMPARISON ------------------
elif option == "Loss Comparison":
    st.subheader("📉 Loss Comparison (ANN vs CNN)")

    path = "metrics/loss_comparison.png"

    if os.path.exists(path):
        st.image(path, caption="Model Loss Comparison")
    else:
        st.warning("loss_comparison.png not found in metrics folder")