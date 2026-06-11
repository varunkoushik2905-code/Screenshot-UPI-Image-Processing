import cv2
import numpy as np
from PIL import Image
from skimage.feature import graycomatrix, graycoprops

def perform_ela(image: np.ndarray, quality: int = 90, scale: int = 15) -> tuple:
    """
    Perform Error Level Analysis (ELA) on the BGR image.
    Compresses the image at 'quality' and computes the absolute difference.
    Returns:
        - ELA BGR image (enhanced difference)
        - Mean ELA difference value (float)
        - Standard Deviation of ELA difference (float)
        - ELA grayscale intensity (for feature analysis)
    """
    # 1. Compress image in memory to avoid writing to disk (cleaner and faster)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, encoded_img = cv2.imencode('.jpg', image, encode_param)
    
    # 2. Decompress
    decompressed_image = cv2.imdecode(encoded_img, cv2.IMREAD_COLOR)
    
    # 3. Calculate absolute difference
    abs_diff = cv2.absdiff(image, decompressed_image)
    
    # 4. Enhance the difference using a scale factor
    ela_enhanced = np.clip(abs_diff * scale, 0, 255).astype(np.uint8)
    
    # 5. Extract statistics
    gray_diff = cv2.cvtColor(abs_diff, cv2.COLOR_BGR2GRAY)
    mean_diff = float(np.mean(gray_diff))
    std_diff = float(np.std(gray_diff))
    
    return ela_enhanced, mean_diff, std_diff, gray_diff

def perform_edge_consistency(gray_image: np.ndarray, t1: int = 50, t2: int = 150) -> tuple:
    """
    Perform Canny Edge Detection and calculate Edge Density.
    Spliced/forged regions often display sudden shifts in edge density or anomalous boundary edges.
    """
    edges = cv2.Canny(gray_image, t1, t2)
    
    # Calculate Edge Density (ratio of edge pixels to total pixels)
    edge_pixels = np.sum(edges > 0)
    total_pixels = edges.size
    edge_density = float(edge_pixels / total_pixels)
    
    return edges, edge_density

def extract_glcm_features(gray_image: np.ndarray) -> dict:
    """
    Perform Gray-Level Co-occurrence Matrix (GLCM) Texture Analysis.
    Quantizes the image to 16 levels to make texture computation fast and robust.
    Extracts features: Contrast, Correlation, Energy, Homogeneity.
    """
    # Quantize to 16 gray levels
    quantized = (gray_image / 16).astype(np.uint8)
    
    # Compute GLCM
    # Distances = 1 pixel, Angles = 0, 45, 90, 135 degrees
    glcm = graycomatrix(quantized, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], 
                        levels=16, symmetric=True, normed=True)
    
    # Extract properties and average them over angles
    contrast = float(np.mean(graycoprops(glcm, 'contrast')))
    correlation = float(np.mean(graycoprops(glcm, 'correlation')))
    energy = float(np.mean(graycoprops(glcm, 'energy')))
    homogeneity = float(np.mean(graycoprops(glcm, 'homogeneity')))
    
    return {
        "contrast": contrast,
        "correlation": correlation,
        "energy": energy,
        "homogeneity": homogeneity
    }

def apply_morphology(ela_gray_diff: np.ndarray, thresh_val: int = 3) -> tuple:
    """
    Apply Morphological Operations (Erosion, Dilation, Opening, Closing)
    on the ELA difference image to filter noise and isolate suspicious regions.
    """
    # 1. Threshold the raw ELA difference to get high error regions
    _, binary_diff = cv2.threshold(ela_gray_diff, thresh_val, 255, cv2.THRESH_BINARY)
    
    # 2. Kernel definition
    kernel_3x3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    kernel_5x5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    
    # 3. Apply Opening (Erosion followed by Dilation) to remove salt/pepper noise
    opening = cv2.morphologyEx(binary_diff, cv2.MORPH_OPEN, kernel_3x3)
    
    # 4. Apply Closing (Dilation followed by Erosion) to join neighboring high-error regions
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel_5x5)
    
    # 5. Apply Dilation to highlight forged regions
    dilated = cv2.dilate(closing, kernel_5x5, iterations=1)
    
    # 6. Apply Erosion
    eroded = cv2.erode(dilated, kernel_3x3, iterations=1)
    
    # Compute morphological pixel ratio
    morph_pixels = np.sum(dilated > 0)
    morph_ratio = float(morph_pixels / dilated.size)
    
    return {
        "binary_diff": binary_diff,
        "opening": opening,
        "closing": closing,
        "dilated": dilated,
        "eroded": eroded,
        "morph_ratio": morph_ratio
    }

def detect_suspicious_regions_overlay(image: np.ndarray, morph_mask: np.ndarray) -> np.ndarray:
    """
    Overlay suspicious morphological regions on the original image in semi-transparent red.
    """
    overlay = image.copy()
    # Find contours of morphological mask
    contours, _ = cv2.findContours(morph_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w > 10 and h > 10:  # ignore extremely small components
            # Draw solid rectangle in overlay
            cv2.rectangle(overlay, (x, y), (x+w, y+h), (0, 0, 255), -1)
            
    # Alpha blend overlay with original image
    alpha = 0.3
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, overlay)
    
    # Also draw outlines on the blended result
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w > 10 and h > 10:
            cv2.rectangle(overlay, (x, y), (x+w, y+h), (0, 0, 255), 2)
            
    return overlay

def forgery_pipeline(image: np.ndarray, gray_image: np.ndarray) -> dict:
    """
    Full forgery detection pipeline combining ELA, Canny, GLCM, and Morphological operations.
    """
    # Error Level Analysis
    ela_enhanced, ela_mean, ela_std, ela_gray_diff = perform_ela(image, quality=90, scale=15)
    
    # Canny Edge Consistency
    edges, edge_density = perform_edge_consistency(gray_image, t1=50, t2=150)
    
    # GLCM Texture Analysis
    glcm_feats = extract_glcm_features(gray_image)
    
    # Morphological Operations
    morph_results = apply_morphology(ela_gray_diff, thresh_val=3)
    
    # Suspicious Region Highlighting Overlay
    suspicious_overlay = detect_suspicious_regions_overlay(image, morph_results["dilated"])
    
    return {
        "ela_enhanced": ela_enhanced,
        "ela_mean": ela_mean,
        "ela_std": ela_std,
        "edges": edges,
        "edge_density": edge_density,
        "glcm": glcm_feats,
        "morph": morph_results,
        "suspicious_overlay": suspicious_overlay
    }
