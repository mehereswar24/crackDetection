import cv2
from core.pipeline import run_detection
from modules.temporal.align import align_images
from modules.temporal.compare import compute_growth

# Load images
img1 = cv2.imread("data/uploads/wall1.jpg")
img2 = cv2.imread("data/uploads/wall2.png")  # second image

# Align images
aligned_img2 = align_images(img1, img2)

# Run detection
res1 = run_detection(img1)
res2 = run_detection(aligned_img2)

# Compute growth
growth_mask, growth_area = compute_growth(res1["mask"], res2["mask"])

# Display
def resize(img, w=800):
    h, ww = img.shape[:2]
    return cv2.resize(img, (w, int(h*w/ww)))

cv2.imshow("Image1", resize(img1))
cv2.imshow("Image2", resize(aligned_img2))
cv2.imshow("Growth", resize(growth_mask * 255))

cv2.waitKey(0)
cv2.destroyAllWindows()

print("\n--- Growth Analysis ---")
print("Growth Area:", growth_area)