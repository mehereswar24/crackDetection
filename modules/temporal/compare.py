import numpy as np
import cv2

def compute_growth(mask1, mask2):

    # Resize if different sizes
    if mask1.shape != mask2.shape:
        mask2 = cv2.resize(mask2, (mask1.shape[1], mask1.shape[0]))#euqal size

    m1 = (mask1 > 0).astype(np.uint8)
    m2 = (mask2 > 0).astype(np.uint8)

    growth = np.logical_and(m2 == 1, m1 == 0)#growth
    growth = growth.astype(np.uint8) * 255#convert back

    return growth