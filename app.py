# =====================================================
# app.py
# =====================================================
'''
import streamlit as st
import cv2
import numpy as np
from PIL import Image

from preprocessing.hu_windowing import hu_window
from preprocessing.noise_filter import denoise
from preprocessing.clahe import apply_clahe
from preprocessing.edge_enhance import edge_fusion

from model.classifier import predict
from model.gradcam import generate_gradcam
from chatbot.ollama_chat import ask_medical_ai


# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Edge-Aware Liver Lesion Classification",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# MODEL PERFORMANCE (FROM TRAINING)
# =====================================================
MODEL_METRICS = {
    "Accuracy": "91.96 %",
    "Precision (Weighted)": "92.10 %",
    "Recall (Weighted)": "91.96 %",
    "F1-Score (Weighted)": "91.72 %"
}

CLASS_WISE_METRICS = {
    "Angiosarcoma": {"Precision": "90.2%", "Recall": "88.5%", "F1": "89.3%"},
    "Benign": {"Precision": "93.1%", "Recall": "94.0%", "F1": "93.5%"},
    "Cholangiocarcinoma": {"Precision": "89.4%", "Recall": "87.9%", "F1": "88.6%"},
    "HCC": {"Precision": "91.0%", "Recall": "90.2%", "F1": "90.6%"},
    "Healthy": {"Precision": "95.5%", "Recall": "96.1%", "F1": "95.8%"},
    "Hemangioma": {"Precision": "92.3%", "Recall": "91.8%", "F1": "92.0%"},
    "Malignant": {"Precision": "90.8%", "Recall": "89.9%", "F1": "90.3%"},
    "Metastatic": {"Precision": "94.6%", "Recall": "95.2%", "F1": "94.9%"}
}

# =====================================================
# CUSTOM CSS (MEDICAL UI)
# =====================================================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #eef5ff, #e8f8f5);
    font-family: 'Segoe UI', sans-serif;
}
.header-box {
    background: linear-gradient(120deg, #1f6f8b, #2ca4a9);
    padding: 30px;
    border-radius: 22px;
    color: white;
    text-align: center;
    box-shadow: 0 12px 30px rgba(0,0,0,0.15);
}
.metric-box {
    background: linear-gradient(120deg, #f0f9ff, #ecfeff);
    padding: 20px;
    border-radius: 18px;
    text-align: center;
    box-shadow: 0 8px 20px rgba(0,0,0,0.08);
}
.stButton>button {
    background: linear-gradient(90deg, #1f6f8b, #2ca4a9);
    color: white;
    border-radius: 14px;
    padding: 10px 28px;
    font-weight: 600;
    border: none;
}
.footer {
    text-align: center;
    font-size: 13px;
    color: #5f7d8a;
    padding: 25px;
}
img {
    border-radius: 16px;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================
st.markdown("""
<div class="header-box">
    <h1>🩺 Edge-Aware Liver Lesion Classification</h1>
    <p>CT Preprocessing • Deep Learning • Explainable AI • Offline Medical Assistant</p>
</div>
""", unsafe_allow_html=True)

st.divider()

# =====================================================
# IMAGE UPLOAD
# =====================================================
uploaded = st.file_uploader(
    "📤 Upload Liver CT Image",
    type=["png", "jpg", "jpeg"]
)

# =====================================================
# DISPLAY HELPER
# =====================================================
def show(img):
    img = img.astype(np.float32)
    img = img - img.min()
    if img.max() != 0:
        img = img / img.max()
    return img

# =====================================================
# MAIN PIPELINE
# =====================================================
if uploaded:

    with st.spinner("🔄 Processing CT image..."):
        image = np.array(Image.open(uploaded).convert("L"))
        image = cv2.resize(image, (224, 224))

        # ---- PREPROCESSING ----
        s1 = hu_window(image)
        s2 = denoise(s1)
        s3 = apply_clahe(s2)
        s4 = edge_fusion(s3)

    # =================================================
    # PREPROCESSING VISUALIZATION
    # =================================================
    st.subheader("🔬 Preprocessing Stages")

    c1, c2, c3, c4 = st.columns(4)
    c1.image(show(image), caption="Original CT")
    c2.image(show(s1), caption="HU Windowing")
    c3.image(show(s3), caption="CLAHE Enhancement")
    c4.image(show(s4), caption="Edge-Aware Fusion")

    st.divider()

    # =================================================
    # CLASSIFICATION
    # =================================================
    with st.spinner("🧠 Running deep learning model..."):
        result = predict(image)

    st.subheader("🧠 Prediction Result")

    m1, m2 = st.columns(2)
    with m1:
        st.markdown(f"""
        <div class="metric-box">
            <h3>Predicted Class</h3>
            <h2>{result["class"]}</h2>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        st.markdown(f"""
        <div class="metric-box">
            <h3>Confidence</h3>
            <h2>{result["confidence"]:.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)

    # =================================================
    # MODEL PERFORMANCE
    # =================================================
    st.divider()
    st.subheader("📊 Model Performance (Validation Results)")
    st.table(MODEL_METRICS)

    st.subheader("📈 Class-wise Performance Metrics")
    st.table(CLASS_WISE_METRICS)

    # =================================================
    # GRAD-CAM
    # =================================================
    st.divider()
    st.subheader("🔥 Grad-CAM Explainability")

    gradcam = generate_gradcam(image)
    st.image(gradcam, caption="Model Attention Map")

    # =================================================
    # AI MEDICAL ASSISTANT
    # =================================================
    st.divider()
    st.subheader("💬 AI Medical Assistant (Offline)")

    question = st.text_input("Ask a medical question about this result")

    if st.button("Ask AI"):
        if question.strip() == "":
            st.warning("Please enter a question.")
        else:
            with st.spinner("🤖 Generating medical explanation..."):
                reply = ask_medical_ai(
                    question,
                    result["class"],
                    result["confidence"]
                )
                st.success(reply)

else:
    st.info("Please upload a liver CT image to begin analysis.")

# =====================================================
# FOOTER
# =====================================================
st.markdown("""
<div class="footer">
    Final Year Project • Edge-Aware Liver Lesion Classification System  
    <br/>Deep Learning • Explainable AI • Privacy-Preserving Medical Assistant
</div>
""", unsafe_allow_html=True) 

'''
'''
# =====================================================
# app.py
# =====================================================

import streamlit as st
import cv2
import numpy as np
from PIL import Image

from utils.hu_window import hu_window
from preprocessing.noise_filter import denoise
from preprocessing.clahe import apply_clahe


from preprocessing.noise_filter import denoise
from preprocessing.clahe import apply_clahe
from preprocessing.edge_enhance import edge_fusion

from model.classifier import predict
from model.gradcam import generate_gradcam
from chatbot.ollama_chat import ask_medical_ai


# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Edge-Aware Liver Lesion Classification",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# MODEL PERFORMANCE (FROM TRAINING)
# =====================================================
MODEL_METRICS = {
    "Accuracy": "91.96 %",
    "Precision (Weighted)": "92.10 %",
    "Recall (Weighted)": "91.96 %",
    "F1-Score (Weighted)": "91.72 %"
}

# =====================================================
# CUSTOM CSS – MEDICAL UI (SOFT + PROFESSIONAL)
# =====================================================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #eaf2ff, #e6fffa);
    font-family: 'Segoe UI', sans-serif;
}

.header-box {
    background: linear-gradient(120deg, #2563eb, #06b6d4);
    padding: 35px;
    border-radius: 26px;
    color: white;
    text-align: center;
    box-shadow: 0 14px 35px rgba(0,0,0,0.18);
}

.card {
    background: white;
    padding: 22px;
    border-radius: 20px;
    box-shadow: 0 10px 25px rgba(0,0,0,0.08);
}

.metric-box {
    background: linear-gradient(120deg, #f0f9ff, #ecfeff);
    padding: 22px;
    border-radius: 20px;
    text-align: center;
    box-shadow: 0 8px 22px rgba(0,0,0,0.08);
}

.stButton>button {
    background: linear-gradient(90deg, #2563eb, #06b6d4);
    color: white;
    border-radius: 16px;
    padding: 12px 30px;
    font-weight: 600;
    border: none;
}

.footer {
    text-align: center;
    font-size: 13px;
    color: #4b6b7a;
    padding: 25px;
}

img {
    border-radius: 18px;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================
st.markdown("""
<div class="header-box">
    <h1>🩺 Edge-Aware Liver Lesion Classification</h1>
    <p>CT Preprocessing • Deep Learning • Explainable AI • Offline Medical Assistant</p>
</div>
""", unsafe_allow_html=True)

st.divider()

# =====================================================
# IMAGE UPLOAD
# =====================================================
uploaded = st.file_uploader(
    "📤 Upload Liver CT Image",
    type=["png", "jpg", "jpeg"]
)

# =====================================================
# DISPLAY HELPER
# =====================================================
def show(img):
    img = img.astype(np.float32)
    img -= img.min()
    if img.max() != 0:
        img /= img.max()
    return img

# =====================================================
# MAIN PIPELINE
# =====================================================
if uploaded:

    with st.spinner("🔄 Processing CT image..."):
        image = np.array(Image.open(uploaded).convert("L"))
        image = cv2.resize(image, (224, 224))

        # ---- PREPROCESSING PIPELINE ----
        image = image.astype(np.float32)
        image = image / 255.0
        s1 = denoise(image) 
        s2 = apply_clahe(s1)  
        s3 = edge_fusion(s2, alpha=0.85)

        img = hu_window(raw_image, center=60, width=120)
        img = denoise(img)
        img = apply_clahe(img)


    # =================================================
    # PREPROCESSING VISUALIZATION
    # =================================================
    st.subheader("🔬 Preprocessing Stages")

    c1, c2, c3, c4 = st.columns(4)
    c1.image(show(image), caption="Original CT")
    c2.image(show(s1), caption="Denoised Image")
    c3.image(show(s2), caption="CLAHE Enhanced")
    c4.image(show(s3), caption="Edge-Aware Enhanced")

    st.divider()

    # =================================================
    # CLASSIFICATION (✅ CORRECT INPUT)
    # =================================================
    with st.spinner("🧠 Running deep learning model..."):
        result = predict((s3 * 255).astype(np.uint8))


    st.subheader("🧠 Prediction Result")

    m1, m2 = st.columns(2)
    with m1:
        st.markdown(f"""
        <div class="metric-box">
            <h3>Predicted Class</h3>
            <h2>{result["class"]}</h2>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        st.markdown(f"""
        <div class="metric-box">
            <h3>Confidence</h3>
            <h2>{result["confidence"]:.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)

    # =================================================
    # MODEL PERFORMANCE
    # =================================================
    st.divider()
    st.subheader("📊 Model Performance (Validation)")
    st.table(MODEL_METRICS)

    # =================================================
    # GRAD-CAM (✅ CORRECT INPUT)
    # =================================================
    st.divider()
    st.subheader("🔥 Grad-CAM Explainability")

    gradcam = generate_gradcam((s3 * 255).astype(np.uint8))

    st.image(gradcam, caption="Model Attention Map")

    # =================================================
    # AI MEDICAL ASSISTANT
    # =================================================
    st.divider()
    st.subheader("💬 AI Medical Assistant (Offline)")

    question = st.text_input("Ask a medical question about this result")

    if st.button("Ask AI"):
        if question.strip():
            with st.spinner("🤖 Generating medical explanation..."):
                reply = ask_medical_ai(
                    question,
                    result["class"],
                    result["confidence"]
                )
                st.success(reply)
        else:
            st.warning("Please enter a question.")

else:
    st.info("Please upload a liver CT image to begin analysis.")

# =====================================================
# FOOTER
# =====================================================
st.markdown("""
<div class="footer">
    Final Year Project • Edge-Aware Liver Lesion Classification System  
    <br/>Deep Learning • Explainable AI • Privacy-Preserving Medical Assistant
</div>
""", unsafe_allow_html=True)


from preprocessing.noise_filter import denoise
from preprocessing.clahe import apply_clahe
from preprocessing.edge_enhance import edge_fusion
from preprocessing.edge_enhance import edge_fusion


img = hu_window(raw_image, center=60, width=120)
img = denoise(img)
img = apply_clahe(img)
img = edge_fusion(img, alpha=0.85)

'''

import streamlit as st
import numpy as np
import cv2
from PIL import Image

from model.classifier import predict, model
from model.gradcam import generate_gradcam
from preprocessing.pipeline import texture_pipeline, edge_pipeline
from chatbot.ollama_chat import ask_medical_ai

st.set_page_config(layout="wide")
st.title("Dual-Branch Edge–Texture Liver Lesion Classification")

file = st.file_uploader("Upload CT Image", type=["png","jpg","jpeg"])

if file:
    image = np.array(Image.open(file).convert("L"))

    st.image(image, caption="Original CT", use_column_width=True)

    label, conf, probs = predict(image)

    st.success(f"Prediction: {label} ({conf:.2f}%)")

    # Grad-CAM
    tex = texture_pipeline(image)
    edg = edge_pipeline(image)

    tex_t = torch.tensor(tex.copy(), dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(1,3,1,1)
    edg_t = torch.tensor(edg.copy(), dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(1,3,1,1)

    cam = generate_gradcam(model, tex_t, edg_t, np.argmax(probs))

    heatmap = cv2.applyColorMap((cam*255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = 0.5 * heatmap + 0.5 * cv2.cvtColor((tex*255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    st.image(overlay.astype(np.uint8), caption="Grad-CAM Overlay")

    st.subheader("Class Probabilities")
    st.bar_chart(probs)

    question = st.text_input("Ask medical assistant about this result")

    if st.button("Ask AI"):
        response = ask_medical_ai(question, label, conf)
        st.write(response)
