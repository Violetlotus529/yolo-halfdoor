from pathlib import Path

import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output" / "batch_crops"

MODEL_NAME = "yolov8n.pt"

def load_model():
    model = YOLO(MODEL_NAME)
    return model

def get_image_paths(input_dir):
    image_paths = list(input_dir.glob("*.jpg"))
    return image_paths

def detect_objects(model, image_path):
    results = model(image_path)
    return results

def extract_boxes(results):
    boxes = []

    result = results[0]

    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        confidence = box.conf[0]
        class_id = box.cls[0]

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

def save_crops(crops, output_dir, image_name):
    output_dir.mkdir(parents=True, exist_ok=True)

    for index, crop_image in enumerate(crops):
        output_path = output_dir / f"{image_name}_crop_{index}.jpg"
        cv2.imwrite(str(output_path), crop_image)

def process_image(model, image_path):
    results = detect_objects(model, image_path)

    boxes = extract_boxes(results)

    image = cv2.imread(str(image_path))
    if image is None:
        raise(f"画像を読み込めません: {image_path}")
    
    crops = crop_objects(boxes, image)

    save_crops(crops, OUTPUT_DIR, image_path)

    print("画像:", image_path.name)
    print("検出数:", len(boxes))
    print("切り出し数:", len(crops))

def main():
    model = load_model()

    image_paths = get_image_paths(INPUT_DIR)

    for image_path in image_paths:
        process_image(model, image_path)

    print("処理画像数:", len(image_paths))
    print("保存先:", OUTPUT_DIR)

if __name__ == "__main__":
    main()