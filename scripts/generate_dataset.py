import os
import cv2
import numpy as np
import random

# Ensure output directories exist
os.makedirs(os.path.join("data", "dataset", "genuine"), exist_ok=True)
os.makedirs(os.path.join("data", "dataset", "forged"), exist_ok=True)
os.makedirs(os.path.join("data", "samples"), exist_ok=True)

def draw_mock_screenshot(app_type: str, genuine: bool = True) -> np.ndarray:
    """
    Programmatically draws a high-fidelity UPI payment receipt screenshot.
    Simulates GPay, PhonePe, and Paytm.
    If genuine=False, simulates a forged receipt:
      - Uses mismatched fonts/sizes for amounts/Txn IDs.
      - Slightly shifts text alignment.
      - Pastes patches with double JPEG compression artifacts.
    """
    # Canvas size: 800 x 1200, white background
    img = np.ones((1200, 800, 3), dtype=np.uint8) * 255
    
    # Common Mock Data
    names = ["Rohan Sharma", "Sneha Patel", "Amit Verma", "Priya Singh", "Karan Johar", "Anjali Nair"]
    upi_ids = ["rohan@ybl", "sneha@oksbi", "amit@paytm", "priya@axl", "karan@paytm", "anjali@ybl"]
    amounts = ["1,200", "5,000", "15,500", "750", "25,000", "4,500"]
    txn_ids = [str(random.randint(300000000000, 399999999999)) for _ in range(10)]
    dates = ["01 Jun 2026", "28 May 2026", "15 May 2026", "10 May 2026"]
    times = ["10:15 AM", "06:45 PM", "01:20 PM", "11:30 AM"]
    
    name = random.choice(names)
    upi_id = random.choice(upi_ids)
    amount = random.choice(amounts)
    txn_id = random.choice(txn_ids)
    date = random.choice(dates)
    time = random.choice(times)
    
    if app_type == "GPay":
        # --- Google Pay Mock ---
        # Draw status circle (Green)
        cv2.circle(img, (400, 200), 50, (76, 175, 80), -1) # Green circle
        # White checkmark in green circle
        cv2.polylines(img, [np.array([[380, 200], [395, 215], [425, 185]], dtype=np.int32)], False, (255, 255, 255), 5)
        
        # Google Pay Text
        cv2.putText(img, "Google Pay", (340, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 120, 120), 2)
        
        # Paid to
        cv2.putText(img, "Paid to", (400 - 30, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1)
        cv2.putText(img, name, (400 - (len(name) * 10), 340), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        cv2.putText(img, upi_id, (400 - (len(upi_id) * 7), 370), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)
        
        # Amount (Center)
        amt_str = f"INR {amount}.00"
        if genuine:
            cv2.putText(img, amt_str, (400 - (len(amt_str) * 14), 470), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
        else:
            # Forged: Mismatched font (TRIPLEX), offset slightly to the right, and slightly different color/thickness
            cv2.putText(img, amt_str, (440 - (len(amt_str) * 14), 465), cv2.FONT_HERSHEY_TRIPLEX, 1.3, (15, 0, 0), 3)
            
        # Status text
        cv2.putText(img, "Completed", (340, 550), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (76, 175, 80), 2)
        
        # Txn Details Box
        cv2.rectangle(img, (100, 650), (700, 950), (245, 245, 245), -1)
        cv2.rectangle(img, (100, 650), (700, 950), (220, 220, 220), 1)
        
        cv2.putText(img, f"UPI Transaction ID: {txn_id}", (130, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)
        cv2.putText(img, f"To: {name}", (130, 750), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)
        cv2.putText(img, f"From: ACCOUNT *******1234", (130, 800), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)
        cv2.putText(img, f"Date: {date}, {time}", (130, 850), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)
        
    elif app_type == "PhonePe":
        # --- PhonePe Mock ---
        # Deep purple top band
        cv2.rectangle(img, (0, 0), (800, 220), (159, 37, 95), -1) # PhonePe purple BGR: (95, 37, 159)
        
        cv2.putText(img, "Transaction Successful", (220, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(img, f"{time} on {date}", (260, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
        
        # Main receipt box
        cv2.rectangle(img, (50, 260), (750, 600), (250, 250, 250), -1)
        cv2.rectangle(img, (50, 260), (750, 600), (200, 200, 200), 1)
        
        cv2.putText(img, "Paid to", (80, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1)
        cv2.putText(img, name, (80, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
        cv2.putText(img, upi_id, (80, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)
        
        # Amount (Right Aligned or Center)
        amt_str = f"INR {amount}"
        if genuine:
            cv2.putText(img, amt_str, (520, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2)
        else:
            # Forged: Text shifted down, font mismatched, edited patch
            cv2.putText(img, amt_str, (500, 390), cv2.FONT_HERSHEY_TRIPLEX, 1.2, (0, 10, 0), 2)
            
        # Debited From
        cv2.putText(img, "Debited from: STATE BANK OF INDIA (*9876)", (80, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)
        
        # Transaction Details Box at the bottom
        cv2.rectangle(img, (50, 650), (750, 1050), (245, 245, 245), -1)
        cv2.rectangle(img, (50, 650), (750, 1050), (220, 220, 220), 1)
        
        cv2.putText(img, "Transaction Details", (80, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (95, 37, 159), 2)
        
        # Transaction ID
        if genuine:
            cv2.putText(img, f"Transaction ID: T{txn_id}", (80, 760), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)
        else:
            # Forged transaction ID: different font, looks suspicious
            cv2.putText(img, f"Transaction ID: T{txn_id}", (80, 780), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
        cv2.putText(img, f"UTR No: {txn_id}", (80, 820), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)
        cv2.putText(img, f"Paid to: {name}", (80, 880), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)
        
    else:
        # --- Paytm Mock ---
        # Paytm header
        cv2.rectangle(img, (0, 0), (800, 250), (0, 43, 91), -1) # Paytm Blue BGR: (91, 43, 0)
        
        # White Paytm Text logo
        cv2.putText(img, "paytm", (350, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        cv2.putText(img, "Paid successfully", (300, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.putText(img, f"To: {name}", (400 - (len(name)*10), 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Amount (Big inside circular frame or block)
        amt_str = f"Rs. {amount}"
        if genuine:
            cv2.putText(img, amt_str, (400 - (len(amt_str)*15), 380), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 43, 91), 3)
        else:
            # Forged amount: different font, size and positioned off-center
            cv2.putText(img, amt_str, (430 - (len(amt_str)*15), 410), cv2.FONT_HERSHEY_TRIPLEX, 1.4, (0, 35, 91), 3)
            
        # Success tick badge
        cv2.circle(img, (400, 480), 30, (0, 186, 0), -1)
        cv2.polylines(img, [np.array([[390, 480], [398, 488], [412, 472]], dtype=np.int32)], False, (255, 255, 255), 3)
        
        # Details Box
        cv2.rectangle(img, (80, 580), (720, 880), (250, 250, 250), -1)
        cv2.rectangle(img, (80, 580), (720, 880), (230, 230, 230), 1)
        
        cv2.putText(img, f"UPI Ref No: {txn_id}", (120, 640), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)
        cv2.putText(img, f"Date: {date}, {time}", (120, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)
        cv2.putText(img, f"From: SBI Bank A/c xx4567", (120, 760), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)
        cv2.putText(img, f"To Wallet/UPI ID: {upi_id}", (120, 820), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)

    # --- Double JPEG Compression & Pasting simulation for Forged image ---
    if not genuine:
        # We simulate the exact way a hacker manipulates a screenshot:
        # They take a screenshot (JPEG 1), edit a text field, and save it again (JPEG 2).
        # This causes the edited bounding box region to have DIFFERENT Error Levels!
        # We select the bounding box region where the amount is drawn and add a subtle high-frequency noise/compression step.
        
        # Define a crop box around amount area: y from 300 to 520, x from 100 to 700
        crop_y1, crop_y2 = 300, 520
        crop_x1, crop_x2 = 100, 700
        crop = img[crop_y1:crop_y2, crop_x1:crop_x2].copy()
        
        # Double compress the crop
        encode_param1 = [int(cv2.IMWRITE_JPEG_QUALITY), 65] # Heavily compress the patch
        _, encoded_crop = cv2.imencode('.jpg', crop, encode_param1)
        decoded_crop = cv2.imdecode(encoded_crop, cv2.IMREAD_COLOR)
        
        # Paste it back
        img[crop_y1:crop_y2, crop_x1:crop_x2] = decoded_crop
        
        # Further slightly shift the brightness of this local region by 2 pixels to simulate pasting misalignment
        img[crop_y1:crop_y2, crop_x1:crop_x2] = np.clip(img[crop_y1:crop_y2, crop_x1:crop_x2].astype(int) + 2, 0, 255).astype(np.uint8)

    # Compress the overall final image at a normal quality (e.g. 90)
    encode_param_final = [int(cv2.IMWRITE_JPEG_QUALITY), 90]
    _, encoded_final = cv2.imencode('.jpg', img, encode_param_final)
    final_img = cv2.imdecode(encoded_final, cv2.IMREAD_COLOR)
    
    return final_img

def generate_full_dataset(num_samples_per_class: int = 20):
    print(f"Generating {num_samples_per_class} Genuine and {num_samples_per_class} Forged screenshots...")
    apps = ["GPay", "PhonePe", "Paytm"]
    
    # 1. Generate dataset
    for i in range(num_samples_per_class):
        app = random.choice(apps)
        
        # Genuine
        gen_img = draw_mock_screenshot(app, genuine=True)
        gen_path = os.path.join("data", "dataset", "genuine", f"genuine_{app}_{i:03d}.jpg")
        cv2.imwrite(gen_path, gen_img)
        
        # Forged
        forg_img = draw_mock_screenshot(app, genuine=False)
        forg_path = os.path.join("data", "dataset", "forged", f"forged_{app}_{i:03d}.jpg")
        cv2.imwrite(forg_path, forg_img)
        
    # 2. Generate separate sample images for the Streamlit dashboard quickly to load
    cv2.imwrite(os.path.join("data", "samples", "sample_genuine.jpg"), draw_mock_screenshot("GPay", genuine=True))
    cv2.imwrite(os.path.join("data", "samples", "sample_forged.jpg"), draw_mock_screenshot("PhonePe", genuine=False))
    
    print("Dataset generation complete!")

if __name__ == "__main__":
    generate_full_dataset(30)
