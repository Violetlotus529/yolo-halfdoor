from pathlib import Path

import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_IMAGE = BASE_DIR / "input" / "sample.jpg"
OUTPUT_DIR = BASE_DIR / "output" / "filtered_crops.jpg"

MODEL_NAME = "yolov8n.pt"

TARGET_CLASS_IDS = [2] # car

def load_model():
    model = YOLO(MODEL_NAME)
    return model

def detect_objects(model, image_path):
    results = model(image_path)
    return results

def extract_filtered_boxes(results, target_class_ids):
    boxes = []

    result = results[0]

    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        confidence = box.conf[0]
        class_id = box.cls[0]

        if class_id not in target_class_ids:
            continue
        
        boxes.append({
            "x1": int(x1),
            "y1": int(y1),
            "x2": int(x2),
            "y2": int(y2),
            "confidence": float(confidence),
            "class_id": int(class_id),
        })

    return boxes

def crop_objects(boxes, image):
    crops = []

    for box in boxes:
        x1 = box["x1"]
        y1 = box["y1"]
        x2 = box["x2"]
        y2 = box["y2"]

        crop_image = image[y1:y2, x1:x2]
        crops.append(crop_image)

    return crops

def save_crops(output_dir, crops):
    output_dir.mkdir(parents=True, exist_ok=True)

    for index, crop_image in enumerate(crops):
        output_path = output_dir / f"car_{index}.jpg"
        cv2.imwrite(str(output_path), crop_image)

def main():
    model = load_model()

    results = detect_objects(model, INPUT_IMAGE)

    boxes = extract_filtered_boxes(results, TARGET_CLASS_IDS)

    image = cv2.imread(str(INPUT_IMAGE))
    if image is None:
        raise FileNotFoundError(f"画像を読み込めません: {INPUT_IMAGE}")
    
    crops = crop_objects(boxes, image)

    save_crops(OUTPUT_DIR, crops)

    print("対象クラス:", TARGET_CLASS_IDS)
    print("抽出数:", len(boxes))
    print("切り出し数:", len(crops))
    print("保存先:", len(OUTPUT_DIR))

if __name__ == "__main__":
    main()