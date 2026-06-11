# 🛡️ AI-Powered UPI Screenshot Fraud Detector & Digital Image Forensics

An advanced, multi-stage digital forensics pipeline and machine learning system designed to analyze UPI (Unified Payments Interface) transaction screenshots (Google Pay, PhonePe, Paytm) and classify them as **Genuine** or **Fraudulent/Forged**. 

The system leverages custom **Digital Image Processing (DIP)** algorithms, **Optical Character Recognition (OCR)**, **UI Layout Verification**, and a **Random Forest Classifier** to spot copy-paste modifications, abnormal compression rates, texture anomalies, and alignment deviations.

---

## 🚀 Key Features

*   **Glassmorphic Dark Mode Dashboard**: An interactive, premium Streamlit web application with real-time SVG probability gauges, side-by-side forensic visualizers, and raw diagnostic readouts.
*   **JPEG Error Level Analysis (ELA)**: Re-saves images at specific ratios to compute compression error rates, exposing localized changes (double compression footprints) where text/graphics have been spliced.
*   **GLCM Texture Metrics**: Extracts Gray-Level Co-occurrence Matrix (GLCM) statistics—Homogeneity, Contrast, Energy, and Correlation—to identify texture boundaries indicative of image tampering.
*   **EasyOCR Information Extraction**: Automatically reads financial metadata: transaction status, amounts, sender/receiver UPI IDs, timestamps, and reference/transaction numbers.
*   **Template UI Verification**: Checks structural layout consistency (bounding boxes, field placement) against pre-configured coordinates of authentic UPI app user interfaces.
*   **Random Forest Classifier**: Compiles a 10-dimensional feature vector for precise machine learning-driven forgery classification, with a robust heuristic rule-based fallback mechanism.

---

## 📊 Pipeline Architecture

```mermaid
graph TD
    A[Input UPI Screenshot] --> B[DIP Preprocessing]
    B --> B1[CLAHE Contrast Enhancement]
    B --> B2[Gaussian Blur Noise Filter]
    B --> B3[Standardized Dimensions 800x1200]
    
    B3 --> C[OCR Engine EasyOCR]
    C --> C1[Text field values extraction]
    C --> C2[Confidence score calculation]
    
    B3 --> D[Image Segmentation]
    D --> D1[Otsu Adaptive Thresholding]
    D --> D2[Contour Extraction & Bounding Boxes]
    
    B3 --> E[DIP Forensics / Forgery Detection]
    E --> E1[Error Level Analysis ELA]
    E --> E2[GLCM Texture Contrast & Homogeneity]
    E --> E3[Canny Edge Map & Morph Dilations]
    
    C1 --> F[UI Layout Verifier]
    F --> F1[App Template Alignment Check]
    
    C2 & E1 & E2 & E3 & F1 --> G[10-D Feature Vector Compiler]
    G --> H{Random Forest Model Loaded?}
    H -- Yes --> I[Machine Learning Inference]
    H -- No --> J[Rule-Based Heuristic Inference]
    
    I & J --> K[Streamlit Glass-UI Dashboard Report]
```

---

## 📂 Project Structure

```
wise-hypatia/
│
├── app.py                      # Main Streamlit Web Dashboard application
├── requirements.txt            # Project python dependencies
├── .gitignore                  # Git untracked pattern matching rules
│
├── src/                        # Core algorithmic package modules
│   ├── __init__.py
│   ├── preprocessing.py        # Standardizes canvas, color space & contrast
│   ├── ocr_engine.py           # Runs OCR text processing & field extraction
│   ├── segmentation.py         # Adaptive thresholding and contour bounds
│   ├── forgery_detector.py     # ELA, Canny edges, GLCM texture, and Morph analysis
│   ├── ui_verifier.py          # Verifies coordinate layouts against templates
│   └── ml_classifier.py        # Compiles features & runs ML/Heuristic prediction
│
├── scripts/                    # CLI scripts for testing and automation
│   ├── generate_dataset.py     # Programmatic generation of mock screenshots
│   ├── train_model.py          # Extracts features and trains Random Forest classifier
│   └── test_pipeline.py        # Quick CLI pipeline verification script
│
└── data/                       # Dataset, models, and sample directories
    ├── samples/                # Automatically generated quick-test screenshots
    ├── models/                 # Saved machine learning models (.pkl)
    └── dataset/                # Train/test folders (dynamically generated)
```

---

## 🛠️ Setup & Installation

Follow these steps to configure the project environment:

### 1. Clone the Repository
```bash
git clone https://github.com/varunkoushik2905-code/Screenshot-UPI-Image-Processing.git
cd Screenshot-UPI-Image-Processing
```

### 2. Create and Activate a Virtual Environment (Recommended)
On Windows:
```bash
python -m venv .venv
.venv\Scripts\activate
```
On macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 💻 Running the Project

### 1. Run the Interactive Web UI
Launch the Streamlit dashboard:
```bash
streamlit run app.py
```
This starts a local development server (typically at `http://localhost:8501`). The sidebar allows you to upload custom screenshots, load programmatic genuine/forged samples, and tweak sensitivity metrics in real-time.

### 2. Generate Synthetic Dataset (For Training)
If you want to train or evaluate the Random Forest model, generate mock GPay, PhonePe, and Paytm screenshots:
```bash
python scripts/generate_dataset.py
```
This will build authentic and altered screenshot images inside `data/dataset/genuine` and `data/dataset/forged`.

### 3. Train the Machine Learning Model
Train the Random Forest classifier on the generated mock dataset:
```bash
python scripts/train_model.py
```
Upon completion, the script outputs accuracy scores, a classification report, and feature importance rankings before saving the model pickle file (`upi_fraud_model.pkl`) to `data/models/`.

### 4. Run Pipeline Unit Check
Perform a standalone CLI evaluation of the pipeline:
```bash
python scripts/test_pipeline.py
```

---

## 🧪 Forensic Feature Matrix

The Random Forest model predicts forgery using a compiled **10-Dimensional Feature Vector**:

1.  **OCR Confidence**: Confidence score returned by EasyOCR (lower for highly distorted fonts).
2.  **ELA Mean Difference**: Average discrepancy in ELA compression error.
3.  **ELA Standard Deviation**: Standard deviation in ELA error distribution.
4.  **Canny Edge Density**: Percentage of edge pixels in the image.
5.  **GLCM Contrast**: Texture intensity differences.
6.  **GLCM Correlation**: How correlated pixels are with neighbors.
7.  **GLCM Energy**: Sum of squared elements in GLCM (order/homogeneity).
8.  **GLCM Homogeneity**: Spatial closeness of GLCM distribution.
9.  **UI Consistency Score**: Distance of key terms (like transaction ID, status) to template anchors.
10. **Morphological Suspicious Pixel Ratio**: Blobs of high-frequency pixels after ELA dilation.

---

## 🛡️ License

Distributed under the MIT License. See `LICENSE` for more information.
