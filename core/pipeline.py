import cv2
from modules.preprocessing.preprocess import to_grayscale, bilateral_denoise
from modules.segmentation.segment import (
    enhance_contrast,
    detect_edges,
    clean_mask,
    filter_components
)

def run_detection(img):    
    gray = to_grayscale(img)    
    smooth = bilateral_denoise(gray)
    enhanced = enhance_contrast(smooth)
    edges = detect_edges(enhanced)
    cleaned = clean_mask(edges)
    filtered = filter_components(cleaned)
    overlay = img.copy()
    overlay[filtered == 255] = [255, 0, 0]
    return filtered, overlay