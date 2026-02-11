import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image, ImageOps
import os
import zipfile
import tempfile

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Brain MRI Tumor Detection",
    page_icon="🧠",
    layout="centered"
)

# =====================================================
# GLOBAL THEME / CSS
# =====================================================
st.markdown("""
<style>
/* Import Poppins Font */
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

/* GLOBAL RESETS & THEME ENFORCEMENT */
html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

/* Force light background */
.stApp {
    background-color: #F8F9FA !important;
}

/* TEXT COLOR ENFORCEMENT - Dark gray for better readability */
h1, h2, h3, h4, h5, h6 {
    color: #1A1A1A !important;
}

p, div, span, label, li, a {
    color: #2D3748 !important;
}

/* EXCEPTION: Primary Buttons (White Text) */
button[kind="primary"] * {
    color: #FFFFFF !important;
}

/* EXCEPTION: Sidebar (Light Background, Dark Text) */
[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1px solid #E2E8F0;
}

[data-testid="stSidebar"] * {
    color: #2D3748 !important;
}

/* CUSTOM CARDS */
.upload-container, .prediction-card, .stat-box {
    background-color: none !important;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
}

/* Specific Element Tuning */
.upload-container {
    padding: 2rem;
    text-align: center;
    margin-bottom: 2rem;
}

.prediction-card {
    padding: 2rem;
    margin-top: 2rem;
    text-align: center;
}

.stat-box {
    padding: 1.5rem;
    text-align: center;
}
.stat-value {
    font-size: 2.25rem;
    font-weight: 700;
    color: #1A1A1A !important;
}
.stat-label {
    font-size: 0.875rem;
    color: #718096 !important;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Footer */
.footer {
    text-align: center;
    margin-top: 4rem;
    padding-top: 2rem;
    border-top: 1px solid #E2E8F0;
    color: #718096 !important;
}

/* ALERT BORDERS */
.border-danger { border-left: 6px solid #DC2626 !important; }
.border-success { border-left: 6px solid #059669 !important; }

/* TEXT UTILITIES */
.text-danger { color: #DC2626 !important; }
.text-success { color: #059669 !important; }
.text-primary { color: #2563EB !important; }

/* Streamlit Native Elements */
.stRadio > label {
    color: #2D3748 !important;
    font-weight: 500;
}

.stFileUploader > label {
    color: #2D3748 !important;
    font-weight: 500;
}

/* Info boxes */
.stAlert {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
}

/* Caption text */
.stCaption {
    color: #718096 !important;
}

/* Radio button labels */
[data-testid="stMarkdownContainer"] p {
    color: #2D3748 !important;
}

/* FIX: Force File Uploader to Light Theme */
section[data-testid="stFileUploaderDropzone"] {
    background-color: #F7FAFC !important;
    border: 2px dashed #CBD5E0 !important;
    border-radius: 12px !important;
}

section[data-testid="stFileUploaderDropzone"] span, 
section[data-testid="stFileUploaderDropzone"] small,
section[data-testid="stFileUploaderDropzone"] div {
    color: #4A5568 !important; 
}

section[data-testid="stFileUploaderDropzone"] button {
    background-color: #FFFFFF !important;
    color: #2D3748 !important;
    border: 1px solid #CBD5E0 !important;
    font-weight: 500 !important;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD MODEL (CACHED)
# =====================================================
@st.cache_resource
def load_model():
    model_path = os.path.join("model", "brain_mri_model.h5")
    if not os.path.exists(model_path):
        return None
    return tf.keras.models.load_model(model_path)

# =====================================================
# CONSTANTS
# =====================================================
IMG_SIZE = (224, 224)
CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
TUMOR_CLASSES = ["Glioma", "Meningioma", "Pituitary"]
THRESHOLD = 0.80

# =====================================================
# SIDEBAR
# =====================================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3004/3004458.png", width=50)
    st.markdown("### **System Info**")
    
    st.info(
        """
        **Model:** EfficientNet-B0  
        **Input:** MRI Scan (ZIP / Single Image)  
        **Logic:** Multi-slice / Single-slice Analysis
        """
    )
    st.write("---")
    st.caption("Medical AI v2.1")

    st.markdown("### ⚙️ How it works")
    st.write(
        """
        1. **Upload** a ZIP file or Single MRI Image.
        2. **AI Scans** every slice independently.
        3. **Diagnosis** is based on confidence findings.
        """
    )
    st.markdown("---")

# =====================================================
# MAIN HEADER
# =====================================================
st.markdown("<h1 style='text-align: center; margin-bottom: 0.5rem;'>🧠 Brain MRI Tumor Detection</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #718096; font-size: 1.1rem; margin-bottom: 2rem;'>Professional AI-powered analysis for medical imaging</p>", unsafe_allow_html=True)

# =====================================================
# MAIN APP LOGIC
# =====================================================

# 1. Input Mode Selection
st.markdown('<div class="upload-container">', unsafe_allow_html=True)
st.markdown("<h3 style='margin-bottom: 1rem;'>Select Data Source</h3>", unsafe_allow_html=True)

mode = st.radio(
    "Choose Input Type:",
    ("🖼️ Single MRI Image", "📦 Patient Scan (ZIP)"),
    horizontal=True
)

st.markdown("---")

# 2. File Uploader based on Mode
if mode == "🖼️ Single MRI Image":
    uploaded_file = st.file_uploader(
        "Upload a single MRI image (JPG/PNG)",
        type=["jpg", "jpeg", "png"],
        key="single_uploader"
    )
    help_text = "Analyzes a single slice."

else:
    uploaded_file = st.file_uploader(
        "Upload Patient Scan (ZIP file)",
        type=["zip"],
        key="zip_uploader"
    )
    help_text = "Analyzes all slices. If ANY slice shows a tumor, the patient is flagged."

st.caption(help_text)
st.markdown('</div>', unsafe_allow_html=True)

if uploaded_file is not None:
    with st.spinner("⚡ Analyzing data with EfficientNet-B0..."):
        model = load_model()
        if model is None:
            st.error("❌ Model not found. Please place `brain_mri_model.h5` inside the `model/` folder.")
            st.stop()

        tumor_detected = False
        detected_class = None
        detected_confidence = 0.0
        total_slices = 0
        tumor_positive_slices = 0

        with tempfile.TemporaryDirectory() as temp_dir:
            
            # --- PROCESS: SINGLE IMAGE ---
            if mode == "🖼️ Single MRI Image":
                total_slices = 1
                img = Image.open(uploaded_file).convert("RGB")
                img = ImageOps.fit(img, IMG_SIZE, Image.Resampling.LANCZOS)
                
                # Preprocess
                img_array = image.img_to_array(img)
                # img_array = img_array / 255.0  <-- REMOVED to match training
                img_array = np.expand_dims(img_array, axis=0)
                
                # Predict
                preds = model.predict(img_array, verbose=0)[0]
                
                # Check Threshold
                for idx, class_name in enumerate(CLASS_NAMES):
                    if class_name in TUMOR_CLASSES and preds[idx] >= THRESHOLD:
                        tumor_detected = True
                        detected_class = class_name
                        detected_confidence = preds[idx]
                        tumor_positive_slices = 1
                        break

            # --- PROCESS: ZIP SCAN (Needle in Haystack) ---
            else:
                zip_path = os.path.join(temp_dir, "scan.zip")
                with open(zip_path, "wb") as f:
                    f.write(uploaded_file.read())

                with zipfile.ZipFile(zip_path, "r") as zip_ref:
                    zip_ref.extractall(temp_dir)

                # Iterate ALL files
                for root, _, files in os.walk(temp_dir):
                    for file in files:
                        if file.lower().endswith((".jpg", ".jpeg", ".png")):
                            total_slices += 1
                            
                            img_path = os.path.join(root, file)
                            try:
                                img = Image.open(img_path).convert("RGB")
                                img = ImageOps.fit(img, IMG_SIZE, Image.Resampling.LANCZOS)
                                
                                img_array = image.img_to_array(img)
                                # img_array = img_array / 255.0  <-- REMOVED to match training
                                img_array = np.expand_dims(img_array, axis=0)
                                
                                preds = model.predict(img_array, verbose=0)[0]

                                # Logic: If ANY image is positive, flag it.
                                # Check against threshold
                                for idx, class_name in enumerate(CLASS_NAMES):
                                    if class_name in TUMOR_CLASSES and preds[idx] >= THRESHOLD:
                                        tumor_positive_slices += 1
                                        
                                        # Update global detection if this is the first or highest confidence one
                                        if preds[idx] > detected_confidence:
                                            tumor_detected = True
                                            detected_class = class_name
                                            detected_confidence = preds[idx]
                                        break
                            except Exception:
                                continue # Skip corrupt images

    # =====================================================
    # RESULTS DISPLAY
    # =====================================================
    
    st.markdown("<h3 style='margin-bottom: 1.5rem; margin-top: 2rem;'>📊 Analysis Report</h3>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-value">{total_slices}</div>
            <div class="stat-label">Total Slices</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        # Dynamic color for count
        count_color = "#DC2626" if tumor_positive_slices > 0 else "#1A1A1A"
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-value" style="color: {count_color};">{tumor_positive_slices}</div>
            <div class="stat-label">Positive Slices</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        status_color = "#DC2626" if tumor_detected else "#059669"
        status_text = "DETECTED" if tumor_detected else "CLEAN"
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-value" style="color: {status_color};">{status_text}</div>
            <div class="stat-label">Overall Status</div>
        </div>
        """, unsafe_allow_html=True)

    # Detailed Card
    if tumor_detected:
        st.markdown(f"""
        <div class="prediction-card border-danger">
            <h2 class="text-danger">⚠️ Tumor Detected</h2>
            <p style="color: #718096; margin-bottom: 0.5rem; font-size: 1.1rem;">High-confidence detection of:</p>
            <div style="font-size: 2.5rem; font-weight: 800; color: #1A1A1A; margin-bottom: 0.5rem; text-transform: capitalize;">
                {detected_class}
            </div>
            <div style="font-size: 1.5rem; font-weight: 700; color: #2563EB;">
                {detected_confidence*100:.2f}% Confidence
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="prediction-card border-success">
            <h2 class="text-success">✅ No Tumor Detected</h2>
            <p style="color: #718096; font-size: 1.1rem;">
                Analysis complete. No tumor signatures found above the threshold.
            </p>
        </div>
        """, unsafe_allow_html=True)

else:
    # Empty state instructions
    st.info("👆 Please upload a ZIP file or Single MRI Image above to begin the analysis.")

# Footer
st.markdown('<div class="footer">Brain MRI Tumor Detection System • Medical AI Research v2.0</div>', unsafe_allow_html=True)