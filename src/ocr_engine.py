import easyocr
import re
import numpy as np

# Global OCR Reader to avoid re-initializing on every request (which is slow)
_ocr_reader = None

def get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        # Initializing EasyOCR for English. It download models on first run if not present.
        _ocr_reader = easyocr.Reader(['en'], gpu=False)
    return _ocr_reader

def run_ocr(image: np.ndarray) -> list:
    """
    Run EasyOCR on the image and return raw results.
    Each item in the list is: (bbox, text, confidence)
    """
    reader = get_ocr_reader()
    # EasyOCR can accept OpenCV image directly
    results = reader.readtext(image)
    return results

def extract_upi_fields(ocr_results: list) -> dict:
    """
    Parse EasyOCR results to extract key UPI fields using Regex and spatial cues.
    """
    extracted = {
        "amount": "Not Found",
        "receiver_name": "Not Found",
        "upi_id": "Not Found",
        "txn_id": "Not Found",
        "date_time": "Not Found",
        "status": "Not Found",
        "confidence_score": 0.0,
        "raw_text": []
    }
    
    if not ocr_results:
        return extracted
    
    confidences = []
    text_lines = []
    
    # Store text lines and calculate average confidence
    for bbox, text, conf in ocr_results:
        text_lines.append(text.strip())
        confidences.append(conf)
        
    extracted["confidence_score"] = float(np.mean(confidences)) if confidences else 0.0
    extracted["raw_text"] = text_lines
    
    # Let's run robust parsing
    combined_text = "\n".join(text_lines)
    
    # 1. Amount Extraction
    # Look for Indian Rupee symbol or "Rs" followed by numbers, or stand-alone large numbers with decimal
    # e.g., ₹ 500.00, Rs. 1,000, ₹100
    amt_patterns = [
        r'(?:₹|Rs\.?|INR)\s*([\d,]+\.?\d*)',  # ₹ 500 or Rs. 500
        r'\b([\d,]+\.\d{2})\b',                # float numbers like 500.00 or 1,234.50
    ]
    
    for pat in amt_patterns:
        match = re.search(pat, combined_text, re.IGNORECASE)
        if match:
            extracted["amount"] = f"INR {match.group(1).strip()}"
            break
            
    if extracted["amount"] == "Not Found":
        # Fallback: scan for any large number that is likely the amount
        for line in text_lines:
            if re.match(r'^\s*[\d,]+\.?\d*\s*$', line):
                val = line.replace(",", "").strip()
                try:
                    if float(val) > 0 and float(val) < 1000000:
                        extracted["amount"] = f"INR {line.strip()}"
                        break
                except ValueError:
                    pass

    # 2. Transaction ID / UTR / Ref No
    # UPI transaction ID is usually a 12-digit number (e.g. 301234567890)
    txn_patterns = [
        r'\b(\d{12})\b',                                          # Standalone 12 digits (very common for UTR/Txn ID)
        r'(?:txn|transaction|utr|ref|reference)\s*(?:id|no|num)?\s*[:#-]?\s*(\w+)', # e.g. Txn ID: 12345
    ]
    
    for pat in txn_patterns:
        match = re.search(pat, combined_text, re.IGNORECASE)
        if match:
            extracted["txn_id"] = match.group(1).strip()
            break

    # 3. UPI ID
    # Usually matches standard email-like pattern with a handle (e.g., name@ybl, name@oksbi, name@paytm)
    upi_patterns = [
        r'\b([a-zA-Z0-9\.\-_]+@[a-zA-Z0-9]+)\b',
        r'upi\s*id\s*[:\-]?\s*([a-zA-Z0-9\.\-_@]+)',
    ]
    
    for pat in upi_patterns:
        match = re.search(pat, combined_text, re.IGNORECASE)
        if match:
            extracted["upi_id"] = match.group(1).strip()
            break

    # 4. Payment Status
    status_patterns = [
        r'\b(success|successful|completed|paid|done|failed|processing|pending)\b'
    ]
    
    for pat in status_patterns:
        match = re.search(pat, combined_text, re.IGNORECASE)
        if match:
            extracted["status"] = match.group(1).upper()
            break
            
    # If not found, try to look for green checkmark text or similar
    if extracted["status"] == "Not Found":
        for line in text_lines:
            if "success" in line.lower() or "paid" in line.lower():
                extracted["status"] = "SUCCESS"
                break
            elif "fail" in line.lower():
                extracted["status"] = "FAILED"
                break

    # 5. Date & Time
    # Standard formats: "01 Jun 2026", "01/06/2026", "10:15 PM"
    date_patterns = [
        r'(\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\b)', # 01 Jun 2026
        r'(\b\d{2}/\d{2}/\d{4}\b)', # 01/06/2026
        r'(\b\d{2}\s+(?:hours|minutes|mins)\s+ago\b)', # 2 mins ago
        r'(\b\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)\b)', # 10:15 PM
    ]
    
    date_matches = []
    for pat in date_patterns:
        matches = re.findall(pat, combined_text, re.IGNORECASE)
        if matches:
            date_matches.extend(matches)
            
    if date_matches:
        extracted["date_time"] = " | ".join(date_matches)

    # 6. Receiver Name
    # Usually the first 1-3 lines of text, or following "To", "Paid to", "Transfer to", "Paying"
    # Let's look for "Paid to" or "To" indicator first
    receiver_patterns = [
        r'(?:paid to|transfer to|paying|to:?)\s*([a-zA-Z\s]{3,25})',
    ]
    
    for pat in receiver_patterns:
        match = re.search(pat, combined_text, re.IGNORECASE)
        if match:
            extracted["receiver_name"] = match.group(1).strip()
            break
            
    if extracted["receiver_name"] == "Not Found":
        # Fallback: look at the top lines that contain valid words (name) and avoid numeric or status values
        for line in text_lines[:5]:
            # If line is longer than 3 chars, contains only letters/spaces, and doesn't contain status/amounts
            if len(line) > 3 and re.match(r'^[a-zA-Z\s]+$', line):
                if not any(kw in line.lower() for kw in ["success", "paid", "to", "from", "rs", "inr", "upi"]):
                    extracted["receiver_name"] = line.strip()
                    break

    return extracted
