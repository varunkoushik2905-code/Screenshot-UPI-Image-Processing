import cv2
import numpy as np

def apply_global_threshold(gray_image: np.ndarray, thresh_value: int = 127) -> dict:
    """
    Apply global binary and binary inverse thresholding.
    """
    _, thresh_binary = cv2.threshold(gray_image, thresh_value, 255, cv2.THRESH_BINARY)
    _, thresh_binary_inv = cv2.threshold(gray_image, thresh_value, 255, cv2.THRESH_BINARY_INV)
    return {
        "binary": thresh_binary,
        "binary_inv": thresh_binary_inv
    }

def apply_otsu_threshold(gray_image: np.ndarray) -> np.ndarray:
    """
    Apply Otsu's thresholding which automatically calculates the optimal threshold value.
    """
    _, thresh_otsu = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh_otsu

def segment_regions(image: np.ndarray, thresh_image: np.ndarray, min_area: int = 100) -> tuple:
    """
    Find contours on the binary image, representing segmented regions/text blocks,
    and return an image with highlighted bounding boxes along with list of boxes.
    """
    # Find contours
    contours, _ = cv2.findContours(thresh_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    highlighted_image = image.copy()
    segmented_boxes = []
    
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area > min_area:
            # Draw green bounding box
            cv2.rectangle(highlighted_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            segmented_boxes.append((x, y, w, h))
            
    return highlighted_image, segmented_boxes

def segmentation_pipeline(image: np.ndarray, gray_image: np.ndarray) -> dict:
    """
    Full segmentation pipeline.
    """
    global_thresh = apply_global_threshold(gray_image, thresh_value=127)
    otsu_thresh = apply_otsu_threshold(gray_image)
    
    # We will use the inverse Otsu or binary threshold for finding text region boxes
    # Usually text is dark on light or vice versa; we try to segment regions on Otsu inverse
    _, inv_otsu = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    highlighted_regions, boxes = segment_regions(image, inv_otsu, min_area=150)
    
    return {
        "global_binary": global_thresh["binary"],
        "global_binary_inv": global_thresh["binary_inv"],
        "otsu": otsu_thresh,
        "otsu_inv": inv_otsu,
        "highlighted_regions": highlighted_regions,
        "boxes": boxes
    }
