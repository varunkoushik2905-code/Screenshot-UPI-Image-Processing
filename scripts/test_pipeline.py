import os
import sys
import cv2

# Add project root to sys.path so 'src' package can be found
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.ml_classifier import predict_screenshot
from scripts.generate_dataset import draw_mock_screenshot

def run_test():
    print("--------------------------------------------------")
    print("    UPI Screenshot Fraud Detection Pipeline Test   ")
    print("--------------------------------------------------")
    
    # 1. Ensure test images are generated
    os.makedirs(os.path.join("data", "samples"), exist_ok=True)
    
    gen_img_path = os.path.join("data", "samples", "sample_genuine.jpg")
    forg_img_path = os.path.join("data", "samples", "sample_forged.jpg")
    
    if not os.path.exists(gen_img_path):
        print("Generating genuine sample...")
        gen_img = draw_mock_screenshot("GPay", genuine=True)
        cv2.imwrite(gen_img_path, gen_img)
    else:
        gen_img = cv2.imread(gen_img_path)
        
    if not os.path.exists(forg_img_path):
        print("Generating forged sample...")
        forg_img = draw_mock_screenshot("PhonePe", genuine=False)
        cv2.imwrite(forg_img_path, forg_img)
    else:
        forg_img = cv2.imread(forg_img_path)
        
    # 2. Run Genuine Prediction
    print("\n--- TESTING GENUINE SCREENSHOT ---")
    res_gen = predict_screenshot(gen_img)
    print(f"Classification : {res_gen['classification']}")
    print(f"Fraud Score    : {res_gen['fraud_score']:.2f}%")
    print(f"Identified App : {res_gen['details']['ui_app']}")
    print(f"Extracted Amt  : {res_gen['details']['ocr_fields']['amount']}")
    print(f"Extracted Txn  : {res_gen['details']['ocr_fields']['txn_id']}")
    print(f"Model/Pipeline : {res_gen['model_used']}")
    print(f"Diagnostic     : {res_gen['detailed_reason']}")
    
    # 3. Run Forged Prediction
    print("\n--- TESTING FORGED SCREENSHOT ---")
    res_forg = predict_screenshot(forg_img)
    print(f"Classification : {res_forg['classification']}")
    print(f"Fraud Score    : {res_forg['fraud_score']:.2f}%")
    print(f"Identified App : {res_forg['details']['ui_app']}")
    print(f"Extracted Amt  : {res_forg['details']['ocr_fields']['amount']}")
    print(f"Extracted Txn  : {res_forg['details']['ocr_fields']['txn_id']}")
    print(f"Model/Pipeline : {res_forg['model_used']}")
    print(f"Diagnostic     : {res_forg['detailed_reason']}")
    print("--------------------------------------------------\n")

if __name__ == "__main__":
    run_test()
