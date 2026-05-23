from ultralytics import YOLO
import numpy as np

# load model once
model = YOLO("yolov8n.pt")

def remove_objects(img):
    results = model(img)

    mask = np.ones(img.shape[:2], dtype=np.uint8) * 255

    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()

        for box in boxes:
            x1, y1, x2, y2 = map(int, box)

            # remove detected objects
            mask[y1:y2, x1:x2] = 0

    return mask