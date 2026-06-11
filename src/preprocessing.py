import cv2
import numpy as np

def resize_image(image: np.ndarray, target_width: int = 800, target_height: int = 1200) -> np.ndarray:
    """
    Resize image to standardized dimensions while keeping the aspect ratio or force resizing.
    Standardized size ensures consistent bounding box locations for layout verification.
    """
    return cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_CUBIC)

def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert a BGR image to Grayscale.
    """
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.copy()

def apply_gaussian_blur(image: np.ndarray, kernel_size: int = 5, sigma: float = 0.0) -> np.ndarray:
    """
    Apply Gaussian Blur to remove noise from the image.
    """
    # Ensure kernel size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)

def apply_histogram_equalization(gray_image: np.ndarray) -> np.ndarray:
    """
    Apply global histogram equalization.
    """
    return cv2.equalizeHist(gray_image)

def apply_clahe(gray_image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: int = 8) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)
    to enhance local contrast without over-amplifying noise.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))
    return clahe.apply(gray_image)

def preprocess_pipeline(image: np.ndarray, target_w: int = 800, target_h: int = 1200) -> dict:
    """
    Full preprocessing pipeline yielding intermediate steps for visualization.
    """
    resized = resize_image(image, target_w, target_h)
    gray = convert_to_grayscale(resized)
    blurred = apply_gaussian_blur(gray, kernel_size=5)
    global_equalized = apply_histogram_equalization(blurred)
    clahe_enhanced = apply_clahe(blurred, clip_limit=2.0, tile_grid_size=8)
    
    return {
        "resized": resized,
        "gray": gray,
        "blurred": blurred,
        "global_equalized": global_equalized,
        "clahe_enhanced": clahe_enhanced
    }
