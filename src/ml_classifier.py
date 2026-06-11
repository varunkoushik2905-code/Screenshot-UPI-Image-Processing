import os
import pickle
import numpy as np
import cv2

# Import our other modules
from src.preprocessing import preprocess_pipeline
from src.ocr_engine import run_ocr, extract_upi_fields
from src.segmentation import segmentation_pipeline
from src.forgery_detector import forgery_pipeline
from src.ui_verifier import verify_ui_layout

MODEL_PATH = os.path.join("data", "models", "upi_fraud_model.pkl")

def extract_features_pipeline(image: np.ndarray) -> tuple:
    """
    Run the entire image processing, OCR, layout, and texture pipeline
    on a single image and compile the 10-dimensional feature vector.
    
    Returns:
        - feature_vector: np.ndarray of shape (10,)
        - intermediate_results: dict containing preprocessed images and OCR fields for visualization
    """
    # 1. Preprocessing
    prep = preprocess_pipeline(image)
    gray = prep["clahe_enhanced"]
    
    # 2. OCR Module
    ocr_res = run_ocr(prep["resized"])
    ocr_fields = extract_upi_fields(ocr_res)
    ocr_conf = ocr_fields["confidence_score"]
    
    # 3. Segmentation Module
    seg = segmentation_pipeline(prep["resized"], gray)
    
    # 4. Forgery Detection Module (ELA, Canny, GLCM, Morphology)
    forg = forgery_pipeline(prep["resized"], gray)
    
    # 5. UI Layout Verification Module
    ui_score, app_name, ui_explanation = verify_ui_layout(ocr_res)
    
    # Compile 10 Features
    features = np.array([
        ocr_conf,                          # 1. OCR Confidence
        forg["ela_mean"],                  # 2. ELA Mean difference
        forg["ela_std"],                   # 3. ELA Std difference
        forg["edge_density"],              # 4. Canny Edge Density
        forg["glcm"]["contrast"],          # 5. GLCM Contrast
        forg["glcm"]["correlation"],       # 6. GLCM Correlation
        forg["glcm"]["energy"],            # 7. GLCM Energy
        forg["glcm"]["homogeneity"],       # 8. GLCM Homogeneity
        ui_score,                          # 9. UI Layout Consistency Score
        forg["morph"]["morph_ratio"]       # 10. Morphological Suspicious Pixel Ratio
    ], dtype=np.float32)
    
    intermediate_results = {
        "preprocessing": prep,
        "ocr_fields": ocr_fields,
        "segmentation": seg,
        "forgery": forg,
        "ui_app": app_name,
        "ui_explanation": ui_explanation,
        "ocr_raw": ocr_res
    }
    
    return features, intermediate_results

def fallback_heuristic_predict(features: np.ndarray) -> tuple:
    """
    Robust rule-based heuristic fallback if the ML Random Forest model is not yet trained.
    Returns:
        - label: int (0 for Genuine, 1 for Fraudulent)
        - proba: float (0.0 to 100.0) represent fraud probability
    """
    ocr_conf, ela_mean, ela_std, edge_density, glcm_con, glcm_corr, glcm_nrg, glcm_hom, ui_score, morph_ratio = features
    
    # Heuristic scoring system
    # Base score of fraud (increases with suspicious signals)
    fraud_score = 0.0
    
    # 1. ELA high difference indicates manipulation
    if ela_mean > 2.0:
        fraud_score += 25
    if ela_std > 3.0:
        fraud_score += 15
        
    # 2. Layout mismatch is a strong indicator of manual editing/font substitution
    if ui_score < 0.7:
        fraud_score += 30
    elif ui_score < 0.9:
        fraud_score += 15
        
    # 3. Morphological suspicious regions
    if morph_ratio > 0.005:
        fraud_score += 20
        
    # 4. GLCM abnormal homogeneity (manipulated texture is often too homogeneous or contains copy-pasted blocks)
    if glcm_hom > 0.8:
        fraud_score += 10
        
    # 5. OCR confidence very low (often happens with heavy compression or fonts overlap)
    if ocr_conf < 0.5:
        fraud_score += 10
        
    fraud_score = float(np.clip(fraud_score, 0.0, 100.0))
    label = 1 if fraud_score >= 40.0 else 0
    return label, fraud_score

def predict_screenshot(image: np.ndarray) -> dict:
    """
    Analyze the uploaded image, extract features, run Random Forest inference,
    and construct the final project diagnostic report.
    """
    features, details = extract_features_pipeline(image)
    
    label = 0
    fraud_probability = 0.0
    model_loaded = False
    
    # Try to load trained ML model
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, 'rb') as f:
                model = pickle.load(f)
            # Predict
            # features shape needs to be (1, 10)
            X = features.reshape(1, -1)
            pred = model.predict(X)[0]
            prob = model.predict_proba(X)[0][1] # Probability of fraud (class 1)
            
            label = int(pred)
            fraud_probability = float(prob * 100.0)
            model_loaded = True
        except Exception as e:
            print(f"Error loading Random Forest model: {e}. Falling back to heuristics.")
            
    if not model_loaded:
        label, fraud_probability = fallback_heuristic_predict(features)
        
    decision = "FRAUDULENT" if label == 1 else "GENUINE"
    
    # Formulate detailed explanation
    explanations = []
    if fraud_probability > 70:
        explanations.append("Critical: Multiple digital forgery metrics exceeded safety thresholds.")
    elif fraud_probability > 40:
        explanations.append("Warning: Moderate inconsistencies detected in layout or textures.")
    else:
        explanations.append("Success: Pixel texture, ELA, and layout properties match authentic UPI applications.")
        
    if details["ui_explanation"] and "anomalies" in details["ui_explanation"].lower():
        explanations.append(details["ui_explanation"])
        
    if details["forgery"]["ela_mean"] > 2.5:
        explanations.append(f"Abnormal Error Level Analysis (ELA Mean: {details['forgery']['ela_mean']:.2f}) indicates uneven JPEG double compression, suggesting local content modification.")
        
    if details["forgery"]["morph"]["morph_ratio"] > 0.008:
        explanations.append("Morphological analysis isolated high-frequency spliced edges, indicative of copy-paste actions.")
        
    if details["ocr_fields"]["confidence_score"] < 0.6:
        explanations.append(f"Low OCR text confidence ({details['ocr_fields']['confidence_score']:.2f}) might stem from severe re-saving, artifacts, or non-native mobile fonts.")
        
    detailed_reason = " ".join(explanations)
    
    return {
        "classification": decision,
        "fraud_score": fraud_probability,
        "features": features,
        "details": details,
        "detailed_reason": detailed_reason,
        "model_used": "Random Forest Classifier" if model_loaded else "Weighted Heuristic Pipeline (Fallback)"
    }
