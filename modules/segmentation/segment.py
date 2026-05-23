import cv2
import numpy as np

def enhance_contrast(gray):#improve contrast for grayscale (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)
def detect_edges(img):
    blurred = cv2.GaussianBlur(img, (5, 5), 0)#smooths image to reduce noise before edge detectio
    return cv2.Canny(blurred, 35, 110)#detects strong intensity changes ,white=edges blackno edge
def clean_mask(mask):#dialation followed by erosion to close gaps in edges and remove small noise
    kernel = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
def filter_components(mask):#removes small connected components based on area thresh
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    filtered = np.zeros_like(mask)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > 150:  
            filtered[labels == i] = 255
    return filtered