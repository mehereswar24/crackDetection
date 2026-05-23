from skimage.morphology import skeletonize
import numpy as np
import cv2

def compute_skeleton(binary):
    kernel = np.ones((3,3), np.uint8)
    thick = cv2.dilate(binary, kernel, iterations=1)#dialation to ensure connectivity
    skeleton = skeletonize(thick).astype(np.uint8)#skeletonize to get the skeleton
    skel_img = (skeleton * 255).astype(np.uint8)
    lines = cv2.HoughLinesP(skel_img, 1, np.pi/180, threshold=100,
                           minLineLength=100, maxLineGap=10)#hough transform to find lines in the skeleton
    mask_lines = np.zeros_like(skel_img)#mask to detect the lines
    if lines is not None:#draw the lines on the mask
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(mask_lines, (x1, y1), (x2, y2), 255, 3)
    cleaned = skeleton.copy()#remove the lines from the skeleton
    cleaned[mask_lines == 255] = 0

    return cleaned#skeleton without the lines