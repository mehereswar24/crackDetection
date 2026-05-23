import numpy as np
import cv2


def compute_metrics(mask):
    binary = (mask > 0).astype(np.uint8)
    area = int(np.count_nonzero(binary))
    edges = cv2.Canny(binary * 255, 50, 150)
    length = int(np.sum(edges > 0))
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    widths = dist[binary == 1] * 2
    mean_width = float(np.mean(widths)) if len(widths) > 0 else 0.0
    max_width  = float(np.max(widths))  if len(widths) > 0 else 0.0
    return {
        "area":       area,
        "length":     length,
        "mean_width": mean_width,
        "max_width":  max_width,
    }