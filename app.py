import os
import sys

# Fix Windows Unicode encoding issue with EasyOCR progress bars
os.environ["PYTHONIOENCODING"] = "utf-8"
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr.encoding != 'utf-8':
    sys.stderr.reconfigure(encoding='utf-8')

import streamlit as st
import cv2
import numpy as np
from PIL import Image

# Import our custom modules
from src.preprocessing import preprocess_pipeline
from src.ocr_engine import run_ocr, extract_upi_fields
from src.segmentation import segmentation_pipeline
from src.forgery_detector import forgery_pipeline
from src.ml_classifier import predict_screenshot
from scripts.generate_dataset import draw_mock_screenshot

# Page configuration
st.set_page_config(
    page_title="AI-Powered UPI Fraud Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Glassmorphic Sleek Dark Mode UI
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Space+Grotesk:wght@400;700&display=swap');
    
    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Header Gradient styling */
    .header-container {
        background: linear-gradient(135deg, #1e1b4b 0%, #311042 50%, #0f172a 100%);
        padding: 2.5rem;
        border-radius: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        border: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 2rem;
        text-align: center;
    }
    
    .main-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(to right, #6366f1, #a855f7, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        color: #94a3b8;
        font-size: 1.15rem;
        font-weight: 300;
        letter-spacing: 1px;
    }
    
    /* Card design with glassmorphism */
    .glass-card {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.07);
        padding: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        margin-bottom: 1.5rem;
    }
    
    .glass-header {
        font-size: 1.3rem;
        font-weight: 600;
        color: #f1f5f9;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        padding-bottom: 0.5rem;
    }
    
    /* Badges & Metrics */
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #a855f7;
    }
    
    .badge {
        padding: 0.4rem 0.8rem;
        border-radius: 50px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    
    .badge-genuine {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    
    .badge-fraud {
        background-color: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    
    /* Gauge styles */
    .gauge-wrapper {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 1rem 0;
    }
    
    .gauge-label {
        font-size: 2.2rem;
        font-weight: 800;
        margin-top: -80px;
        z-index: 10;
    }
    
    /* OCR table row */
    .ocr-row {
        display: flex;
        justify-content: space-between;
        padding: 0.6rem 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    .ocr-key {
        color: #94a3b8;
        font-weight: 400;
    }
    
    .ocr-val {
        color: #f1f5f9;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Application Header
st.markdown("""
<div class="header-container">
    <div class="main-title">🛡️ AI-Powered UPI Screenshot Fraud Detection</div>
    <div class="subtitle">Advanced Digital Image Processing, OCR & Random Forest Forgery Classification</div>
</div>
""", unsafe_allow_html=True)

# Ensure sample images exist
os.makedirs(os.path.join("data", "samples"), exist_ok=True)
gen_sample_path = os.path.join("data", "samples", "sample_genuine.jpg")
forg_sample_path = os.path.join("data", "samples", "sample_forged.jpg")

if not os.path.exists(gen_sample_path):
    cv2.imwrite(gen_sample_path, draw_mock_screenshot("GPay", genuine=True))
if not os.path.exists(forg_sample_path):
    cv2.imwrite(forg_sample_path, draw_mock_screenshot("PhonePe", genuine=False))

# --- SIDEBAR CONTROLS ---
st.sidebar.markdown("### 🎛️ System Settings")
quality_recompress = st.sidebar.slider("ELA Quality Ratio", min_value=50, max_value=98, value=90, step=1)
thresh_mor = st.sidebar.slider("Morphology Sensibility", min_value=1, max_value=10, value=3)

st.sidebar.markdown("### 🧪 Simulation & Testing")
st.sidebar.write("No real screenshot ready? Choose a programmatic sample below:")
load_genuine = st.sidebar.button("🟢 Load Genuine Sample Screenshot")
load_forged = st.sidebar.button("🔴 Load Forged Sample Screenshot")

# File upload logic
uploaded_file = st.sidebar.file_uploader("📂 Upload UPI screenshot (GPay, PhonePe, Paytm, etc.)", type=["png", "jpg", "jpeg"])

img_bgr = None
img_source_desc = ""

if load_genuine:
    img_bgr = cv2.imread(gen_sample_path)
    img_source_desc = "Loaded programmatic genuine GPay mock screenshot."
elif load_forged:
    img_bgr = cv2.imread(forg_sample_path)
    img_source_desc = "Loaded programmatic forged PhonePe mock screenshot."
elif uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img_source_desc = f"Uploaded image: {uploaded_file.name}"
else:
    # Default state: Load the genuine sample
    img_bgr = cv2.imread(gen_sample_path)
    img_source_desc = "Default state: Loaded genuine Google Pay sample."

# Main application content
if img_bgr is not None:
    # Run the comprehensive prediction and analysis pipeline
    with st.spinner("Analyzing image textures, compression error rates, OCR data and spatial layouts..."):
        analysis = predict_screenshot(img_bgr)
        
    details = analysis["details"]
    ocr_fields = details["ocr_fields"]
    forgery = details["forgery"]
    preprocessing_images = details["preprocessing"]
    segmentation = details["segmentation"]
    
    # Quick indicator on sidebar
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Pipeline Verification Status")
    st.sidebar.info(img_source_desc)
    st.sidebar.metric(label="OCR Conf Score", value=f"{ocr_fields['confidence_score'] * 100:.1f}%")
    st.sidebar.metric(label="Model Interface", value="Random Forest ML" if analysis["model_used"].startswith("Random") else "Rule-based Fallback")

    # --- TOP METRICS LAYOUT ---
    col1, col2, col3 = st.columns([1, 1, 1.2], gap="large")
    
    with col1:
        st.markdown(f"""
        <div class="glass-card">
            <div class="glass-header">🔍 Classification Decision</div>
            <div style="text-align: center; padding: 1.5rem 0;">
                <span class="badge {'badge-genuine' if analysis['classification'] == 'GENUINE' else 'badge-fraud'}" style="font-size: 1.8rem; padding: 0.6rem 2rem;">
                    {analysis['classification']}
                </span>
                <p style="color: #94a3b8; margin-top: 1.5rem; font-size: 0.95rem;">
                    Identified Application Frame: <b>{details['ui_app']}</b>
                </p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        # Fraud probability gauge using SVG for beautiful responsive look
        fraud_val = analysis["fraud_score"]
        gauge_color = "#34d399" if fraud_val < 30 else "#fbbf24" if fraud_val < 65 else "#f87171"
        
        # Calculate SVG rotation for gauge needle
        # 0% fraud = -90 degrees, 100% fraud = 90 degrees
        angle = -90 + (fraud_val * 1.8)
        
        st.markdown(f"""
        <div class="glass-card">
            <div class="glass-header">🛡️ Fraud Probability Gauge</div>
            <div class="gauge-wrapper">
                <svg width="220" height="130" viewBox="0 0 200 110">
                    <!-- Background Arc -->
                    <path d="M20 100 A 80 80 0 0 1 180 100" fill="none" stroke="rgba(255,255,255,0.06)" stroke-width="15" stroke-linecap="round"/>
                    <!-- Color Arc -->
                    <path d="M20 100 A 80 80 0 0 1 180 100" fill="none" stroke="url(#gradient)" stroke-width="15" stroke-linecap="round" 
                          stroke-dasharray="251.2" stroke-dashoffset="{251.2 - (251.2 * fraud_val / 100)}"/>
                    <!-- Needle -->
                    <g transform="translate(100, 100)">
                        <circle cx="0" cy="0" r="10" fill="#f1f5f9" stroke="rgba(0,0,0,0.3)" stroke-width="2"/>
                        <line x1="0" y1="0" x2="-70" y2="0" stroke="#f1f5f9" stroke-width="4" stroke-linecap="round" transform="rotate({angle})"/>
                    </g>
                    <!-- Definition for Gradient -->
                    <defs>
                        <linearGradient id="gradient" x1="0%" y1="0%" x2="100%" y2="0%">
                            <stop offset="0%" stop-color="#34d399" />
                            <stop offset="50%" stop-color="#fbbf24" />
                            <stop offset="100%" stop-color="#f87171" />
                        </linearGradient>
                    </defs>
                </svg>
                <div class="gauge-label" style="color: {gauge_color};">{fraud_val:.1f}%</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown(f"""
        <div class="glass-card" style="height: 100%;">
            <div class="glass-header">📝 Diagnostic Explanation</div>
            <p style="color: #cbd5e1; font-size: 1rem; line-height: 1.6; min-height: 120px;">
                {analysis['detailed_reason']}
            </p>
            <div style="font-size: 0.8rem; color: #64748b; border-top: 1px solid rgba(255,255,255,0.05); padding-top: 0.5rem; display: flex; justify-content: space-between;">
                <span>Inference Model: {analysis['model_used']}</span>
                <span>Layout Score: {details['forgery']['glcm']['homogeneity']:.3f} Hom</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # --- TABBED ANALYSIS SECTION ---
    st.markdown("### 🧪 Multi-Module Digital Image Processing & Forensic Analysis")
    
    tab_ocr, tab_preprocessing, tab_segmentation, tab_forgery, tab_interactive = st.tabs([
        "🏷️ OCR Fields Panel", 
        "⚙️ Preprocessing Module", 
        "📦 Segmentation Module", 
        "🔮 Forgery Detection Module",
        "⚖️ Image Comparison"
    ])
    
    # 1. OCR Panel
    with tab_ocr:
        col_img, col_data = st.columns([1.2, 1.8], gap="large")
        with col_img:
            st.image(preprocessing_images["resized"], caption="Standardized Dimensions (800 x 1200)", use_container_width=True)
        with col_data:
            st.markdown(f"""
            <div class="glass-card">
                <div class="glass-header">🏷️ Optical Character Recognition (OCR) Fields</div>
                <div class="ocr-row">
                    <span class="ocr-key">Identified UPI App</span>
                    <span class="ocr-val">{details['ui_app']}</span>
                </div>
                <div class="ocr-row">
                    <span class="ocr-key">Receiver Name</span>
                    <span class="ocr-val" style="color: #6366f1;">{ocr_fields['receiver_name']}</span>
                </div>
                <div class="ocr-row">
                    <span class="ocr-key">UPI ID / Handle</span>
                    <span class="ocr-val">{ocr_fields['upi_id']}</span>
                </div>
                <div class="ocr-row">
                    <span class="ocr-key">Transaction Amount</span>
                    <span class="ocr-val" style="color: #10b981; font-size: 1.15rem;">{ocr_fields['amount']}</span>
                </div>
                <div class="ocr-row">
                    <span class="ocr-key">UPI Ref / Txn ID</span>
                    <span class="ocr-val" style="font-family: monospace; letter-spacing: 0.5px;">{ocr_fields['txn_id']}</span>
                </div>
                <div class="ocr-row">
                    <span class="ocr-key">Timestamp</span>
                    <span class="ocr-val">{ocr_fields['date_time']}</span>
                </div>
                <div class="ocr-row" style="border: none;">
                    <span class="ocr-key">Extracted Status</span>
                    <span class="ocr-val">{ocr_fields['status']}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            with st.expander("📄 View OCR Raw Extracted Lines"):
                st.write(ocr_fields["raw_text"])

    # 2. Preprocessing Panel
    with tab_preprocessing:
        st.write("This module standardizes the input image size, converts it to grayscale, removes electronic camera noise with a Gaussian Filter, and balances lighting imbalances using contrast equalization algorithms.")
        
        col_prep1, col_prep2, col_prep3, col_prep4 = st.columns(4)
        
        with col_prep1:
            st.image(preprocessing_images["resized"], caption="1. Resized BGR Canvas", use_container_width=True)
        with col_prep2:
            st.image(preprocessing_images["gray"], caption="2. Grayscale Conversion", use_container_width=True)
        with col_prep3:
            st.image(preprocessing_images["blurred"], caption="3. Gaussian Blur (k=5)", use_container_width=True)
        with col_prep4:
            st.image(preprocessing_images["clahe_enhanced"], caption="4. Local Contrast Enhanced (CLAHE)", use_container_width=True)

    # 3. Segmentation Panel
    with tab_segmentation:
        st.write("Segmentation divides the image into foreground and background. We perform global thresholding, Otsu auto-thresholding, and contour isolation to highlight individual text block bounding boxes.")
        
        col_seg1, col_seg2, col_seg3 = st.columns(3)
        
        with col_seg1:
            st.image(segmentation["global_binary"], caption="Global Binary Thresholding (T=127)", use_container_width=True)
        with col_seg2:
            st.image(segmentation["otsu"], caption="Otsu Adaptive Auto-Thresholding", use_container_width=True)
        with col_seg3:
            st.image(segmentation["highlighted_regions"], caption="Isolated Content Region Bounding Boxes", use_container_width=True)

    # 4. Forgery Detection Panel
    with tab_forgery:
        st.write("DIP Forensics analyzes compression anomalies, local edges, pixel micro-textures, and morphological clusters to detect spliced/forged elements.")
        
        col_forg1, col_forg2, col_forg3, col_forg4 = st.columns(4)
        
        with col_forg1:
            st.image(forgery["ela_enhanced"], caption="Error Level Analysis (ELA Heatmap)", use_container_width=True)
        with col_forg2:
            st.image(forgery["edges"], caption="Canny Edge Boundaries", use_container_width=True)
        with col_forg3:
            st.image(forgery["morph"]["dilated"], caption="Morphological Suspicious Blobs", use_container_width=True)
        with col_forg4:
            st.image(forgery["suspicious_overlay"], caption="Highlighted Tampered Regions Overlay", use_container_width=True)
            
        # Mathematical DIP statistics cards
        col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
        with col_stat1:
            st.markdown(f"""
            <div class="glass-card" style="text-align: center; padding: 1rem;">
                <h4 style="color: #cbd5e1; margin-top:0;">ELA Mean Discrepancy</h4>
                <div class="metric-value" style="color: #ec4899;">{forgery['ela_mean']:.4f}</div>
                <small style="color: #64748b;">Authentic range: < 1.8</small>
            </div>
            """, unsafe_allow_html=True)
        with col_stat2:
            st.markdown(f"""
            <div class="glass-card" style="text-align: center; padding: 1rem;">
                <h4 style="color: #cbd5e1; margin-top:0;">Canny Edge Density</h4>
                <div class="metric-value" style="color: #6366f1;">{forgery['edge_density']*100:.3f}%</div>
                <small style="color: #64748b;">Edge pixels fraction</small>
            </div>
            """, unsafe_allow_html=True)
        with col_stat3:
            st.markdown(f"""
            <div class="glass-card" style="text-align: center; padding: 1rem;">
                <h4 style="color: #cbd5e1; margin-top:0;">GLCM Homogeneity</h4>
                <div class="metric-value" style="color: #a855f7;">{forgery['glcm']['homogeneity']:.4f}</div>
                <small style="color: #64748b;">Texture uniformity score</small>
            </div>
            """, unsafe_allow_html=True)
        with col_stat4:
            st.markdown(f"""
            <div class="glass-card" style="text-align: center; padding: 1rem;">
                <h4 style="color: #cbd5e1; margin-top:0;">GLCM Contrast</h4>
                <div class="metric-value" style="color: #34d399;">{forgery['glcm']['contrast']:.3f}</div>
                <small style="color: #64748b;">Texture local variance</small>
            </div>
            """, unsafe_allow_html=True)

    # 5. Interactive Comparison Panel
    with tab_interactive:
        st.write("Compare the original standardized screenshot side-by-side with either the Edge Map or the ELA Heatmap.")
        
        comp_option = st.radio("Choose overlay mode to compare with original BGR canvas:", 
                               ["Error Level Analysis (ELA)", "Canny Edge Map", "Suspicious Region Red Mask"])
        
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.image(preprocessing_images["resized"], caption="Original Standardized Screenshot", use_container_width=True)
        with col_c2:
            if comp_option == "Error Level Analysis (ELA)":
                st.image(forgery["ela_enhanced"], caption="Error Level Analysis (JPEG Double-Compression Heatmap)", use_container_width=True)
            elif comp_option == "Canny Edge Map":
                st.image(forgery["edges"], caption="Canny Edge Boundaries", use_container_width=True)
            else:
                st.image(forgery["suspicious_overlay"], caption="Highlighted Suspicious/Tampered Regions", use_container_width=True)
else:
    st.warning("Please upload a screenshot from the sidebar or click 'Load Genuine/Forged Sample' to test.")
