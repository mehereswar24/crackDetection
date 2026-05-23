import cv2

def to_grayscale(img):#to grayscale
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def bilateral_denoise(img):#to remove noise while keeping edges sharp
    return cv2.bilateralFilter(img, 9, 75, 75) 