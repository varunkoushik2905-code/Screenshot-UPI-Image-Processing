import numpy as np

def verify_ui_layout(ocr_results: list, target_width: int = 800, target_height: int = 1200) -> tuple:
    """
    Verify whether the screenshot layout matches known UPI applications (Google Pay, PhonePe, Paytm)
    based on relative bounding box positions of key text fields.
    
    Returns:
        - ui_score: float (0.0 to 1.0) representing layout consistency
        - identified_app: str (GPay, PhonePe, Paytm, Generic)
        - explanation: str
    """
    if not ocr_results:
        return 0.0, "Unknown", "No text detected to analyze layout."
        
    # Standardize boxes to normalized coordinates [0.0, 1.0] relative to target_width, target_height
    # EasyOCR bbox format: [[x0, y0], [x1, y1], [x2, y2], [x3, y3]]
    parsed_boxes = []
    
    app_signatures = {
        "GPay": ["google pay", "gpay", "google", "completed", "to:"],
        "PhonePe": ["phonepe", "transaction successful", "paid to", "debited from"],
        "Paytm": ["paytm", "paid successfully to", "upi ref no", "wallet"]
    }
    
    # Detect APP
    app_votes = {"GPay": 0, "PhonePe": 0, "Paytm": 0}
    combined_raw = ""
    
    # Bounding boxes for specific fields
    amt_box = None
    txn_box = None
    rec_box = None
    status_box = None
    
    for bbox, text, conf in ocr_results:
        text_lower = text.lower()
        combined_raw += " " + text_lower
        
        # Calculate bounding box center
        xs = [pt[0] for pt in bbox]
        ys = [pt[1] for pt in bbox]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        
        # Normalized coordinates
        norm_box = {
            "text": text,
            "xmin": x_min / target_width,
            "xmax": x_max / target_width,
            "ymin": y_min / target_height,
            "ymax": y_max / target_height,
            "cy": ((y_min + y_max) / 2) / target_height,
            "cx": ((x_min + x_max) / 2) / target_width
        }
        parsed_boxes.append(norm_box)
        
        # Vote for App
        for app, keywords in app_signatures.items():
            for kw in keywords:
                if kw in text_lower:
                    app_votes[app] += 2
                    
        # Identify key fields by text signatures for layout checks
        if any(sym in text for sym in ["₹", "Rs", "Rs."]) or (re_match_amount(text)):
            # Amount field (usually holds ₹ or Rs, or matching amount regex)
            if amt_box is None or norm_box["cy"] < amt_box["cy"]: # prefer upper amount
                amt_box = norm_box
        
        if any(kw in text_lower for kw in ["txn", "transaction", "utr", "ref"]):
            txn_box = norm_box
        elif len(text.strip()) == 12 and text.strip().isdigit():
            # 12-digit transaction number
            txn_box = norm_box
            
        if any(kw in text_lower for kw in ["paid to", "paying", "transfer to", "to:"]):
            rec_box = norm_box
            
        if any(kw in text_lower for kw in ["success", "completed", "successful", "failed"]):
            status_box = norm_box

    # Determine identified app
    identified_app = "Generic"
    max_votes = 0
    for app, votes in app_votes.items():
        if votes > max_votes:
            max_votes = votes
            identified_app = app
            
    # If no votes, let's look at raw text indicators
    if identified_app == "Generic":
        if "google" in combined_raw or "gpay" in combined_raw:
            identified_app = "GPay"
        elif "phonepe" in combined_raw:
            identified_app = "PhonePe"
        elif "paytm" in combined_raw:
            identified_app = "Paytm"

    # Start consistency scoring
    # Base score is 1.0. We subtract penalties for layout anomalies.
    score = 1.0
    penalties = []
    
    # Generic layout rules:
    # 1. Receiver Name should be in upper half of screenshot (y < 0.5)
    # 2. Amount is typically in upper-middle half (y < 0.6)
    # 3. Transaction ID/Details are in the lower half (y > 0.5)
    # 4. Vertical order of elements: Receiver Name -> Amount -> Status -> Transaction ID
    
    if rec_box and rec_box["cy"] > 0.6:
        score -= 0.2
        penalties.append("Receiver name detected too low on the screen.")
        
    if amt_box and amt_box["cy"] > 0.7:
        score -= 0.2
        penalties.append("Transaction amount detected too low on the screen.")
        
    if txn_box and txn_box["cy"] < 0.4:
        score -= 0.2
        penalties.append("Transaction ID detected abnormally high on the screen.")
        
    # Check vertical ordering
    # Amount should be below Receiver Name (or very close in Paytm)
    if rec_box and amt_box and rec_box["cy"] > amt_box["cy"] + 0.1:
        score -= 0.15
        penalties.append("Vertical layout inversion: Amount detected above Receiver Name.")
        
    # Transaction ID should be below Amount
    if amt_box and txn_box and amt_box["cy"] > txn_box["cy"]:
        score -= 0.2
        penalties.append("Vertical layout inversion: Transaction ID detected above Amount.")
        
    # APP SPECIFIC VERIFICATION
    if identified_app == "GPay":
        # GPay Layout Check
        # GPay Amount is dead center in upper middle: cx in [0.3, 0.7], cy in [0.25, 0.5]
        if amt_box:
            if not (0.25 < amt_box["cy"] < 0.55):
                score -= 0.15
                penalties.append("Google Pay layout mismatch: Amount is not in standard center band.")
        if status_box:
            if not (0.4 < status_box["cy"] < 0.65):
                score -= 0.1
                penalties.append("Google Pay layout mismatch: Status text is out of position.")
                
    elif identified_app == "PhonePe":
        # PhonePe Layout Check
        # Status header is at the top band: cy in [0.05, 0.25]
        if status_box:
            if status_box["cy"] > 0.4:
                score -= 0.15
                penalties.append("PhonePe layout mismatch: Success/status banner is not at the top.")
        # Amount is in the middle: cy in [0.4, 0.65]
        if amt_box:
            if not (0.35 < amt_box["cy"] < 0.7):
                score -= 0.15
                penalties.append("PhonePe layout mismatch: Amount is not in the correct middle block.")
                
    elif identified_app == "Paytm":
        # Paytm Layout Check
        # Paytm has a blue/white upper band, amount is upper-middle: cy in [0.2, 0.5]
        if amt_box:
            if not (0.15 < amt_box["cy"] < 0.55):
                score -= 0.15
                penalties.append("Paytm layout mismatch: Amount is not in correct upper band.")
                
    # Normalize score
    score = float(np.clip(score, 0.1, 1.0))
    
    if len(penalties) == 0:
        explanation = f"Layout verification matches standard {identified_app} design principles."
    else:
        explanation = f"Layout anomalies detected in {identified_app} format: " + " ".join(penalties)
        
    return score, identified_app, explanation

def re_match_amount(text: str) -> bool:
    """Helper to check if text resembles a currency amount."""
    # Matches strings like "500", "500.00", "1,200", etc.
    text_clean = text.replace(",", "").strip()
    if text_clean.isdigit():
        return float(text_clean) > 0 and float(text_clean) < 100000
    try:
        val = float(text_clean)
        return 0 < val < 100000
    except ValueError:
        return False
