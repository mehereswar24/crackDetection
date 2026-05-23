import numpy as np

def compute_measurements(binary, skeleton, width_map):
    length = np.sum(skeleton)#number of white pixels in the skeleton gives the length
    area = np.sum(binary)#area
    widths = width_map[width_map > 0]
    if len(widths) > 0:
        mean_width = np.mean(widths)
        max_width = np.max(widths)
    else:
        mean_width = 0
        max_width = 0
    return length, area, mean_width, max_width