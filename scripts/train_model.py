import os
import sys
import glob
import cv2
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# Add project root to sys.path so 'src' package can be found
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Import feature extractor from src
from src.ml_classifier import extract_features_pipeline

def train_system_model():
    print("--------------------------------------------------")
    print("      UPI Screenshot Forgery ML Model Trainer     ")
    print("--------------------------------------------------")
    
    genuine_dir = os.path.join("data", "dataset", "genuine")
    forged_dir = os.path.join("data", "dataset", "forged")
    
    genuine_files = glob.glob(os.path.join(genuine_dir, "*.jpg"))
    forged_files = glob.glob(os.path.join(forged_dir, "*.jpg"))
    
    total_files = len(genuine_files) + len(forged_files)
    if total_files == 0:
        print("ERROR: No dataset found! Please run the dataset generator first: python scripts/generate_dataset.py")
        return
        
    print(f"Dataset summary:")
    print(f" - Genuine screenshots: {len(genuine_files)}")
    print(f" - Forged screenshots:  {len(forged_files)}")
    print(f" - Total samples:       {total_files}\n")
    
    X = []
    y = []
    
    processed = 0
    # Process Genuine
    print("Processing genuine screenshots (Feature Extraction)...")
    for filepath in genuine_files:
        try:
            img = cv2.imread(filepath)
            if img is None:
                continue
            feats, _ = extract_features_pipeline(img)
            X.append(feats)
            y.append(0) # 0 = Genuine
            processed += 1
            if processed % 5 == 0:
                print(f"  Processed {processed}/{total_files} images...")
        except Exception as e:
            print(f"  Error processing {filepath}: {e}")
            
    # Process Forged
    print("\nProcessing forged screenshots (Feature Extraction)...")
    for filepath in forged_files:
        try:
            img = cv2.imread(filepath)
            if img is None:
                continue
            feats, _ = extract_features_pipeline(img)
            X.append(feats)
            y.append(1) # 1 = Forged
            processed += 1
            if processed % 5 == 0:
                print(f"  Processed {processed}/{total_files} images...")
        except Exception as e:
            print(f"  Error processing {filepath}: {e}")
            
    X = np.array(X)
    y = np.array(y)
    
    print(f"\nFeature extraction completed successfully. Array shape: {X.shape}")
    
    # Split into train & test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    model.fit(X_train, y_train)
    
    # Test evaluation
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print("\n================== MODEL METRICS ==================")
    print(f"Test Accuracy: {acc * 100.0:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Genuine", "Forged"]))
    
    # Feature Importances
    feature_names = [
        "OCR Confidence",
        "ELA Mean Diff",
        "ELA Std Diff",
        "Canny Edge Density",
        "GLCM Contrast",
        "GLCM Correlation",
        "GLCM Energy",
        "GLCM Homogeneity",
        "UI Consistency Score",
        "Morph Suspicious Ratio"
    ]
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\nFeature Importance Rankings:")
    for rank, idx in enumerate(indices):
        print(f"  {rank+1}. {feature_names[idx]:<25}: {importances[idx] * 100.0:.2f}%")
    print("===================================================\n")
    
    # Save the model
    os.makedirs(os.path.join("data", "models"), exist_ok=True)
    model_save_path = os.path.join("data", "models", "upi_fraud_model.pkl")
    with open(model_save_path, 'wb') as f:
        pickle.dump(model, f)
        
    print(f"Model saved successfully to: {model_save_path}")

if __name__ == "__main__":
    train_system_model()
