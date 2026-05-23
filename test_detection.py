import cv2
from core.pipeline import run_detection

img = cv2.imread("data/uploads/wall1.jpg")

result = run_detection(img)

# Resize helper
def resize_display(image, width=800):
    h, w = image.shape[:2]
    ratio = width / w
    return cv2.resize(image, (width, int(h * ratio)))

cv2.imshow("Overlay", resize_display(result["overlay"]))
cv2.imshow("Mask", resize_display(result["mask"]))
cv2.imshow("Skeleton", resize_display(result["skeleton"] * 255))
cv2.waitKey(0)
cv2.destroyAllWindows()

print("\n--- Crack Analysis ---")
print("Length:", result["length"])
print("Area:", result["area"])
print("Mean Width:", round(result["mean_width"], 2))
print("Max Width:", round(result["max_width"], 2))