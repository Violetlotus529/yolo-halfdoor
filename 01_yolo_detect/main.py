from pathlib import Path

import cv2
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_IMAGE = BASE_DIR / "input" / "sample.jpg"
OUTPUT_IMAGE = BASE_DIR / "output" / "result.jpg"

MODEL_NAME = "yolov8n.pt"


def load_model():
    model = YOLO(MODEL_NAME)
    return model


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


def draw_boxes(image, boxes):
    for box in boxes:
        x1 = box["x1"]
        y1 = box["y1"]
        x2 = box["x2"]
        y2 = box["y2"]

        confidence = box["confidence"]
        class_id = box["class_id"]

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        label = f"id:{class_id} conf:{confidence:.2f}"
        cv2.putText(
            image,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    return image


def save_image(image, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def main():
    model = load_model()

    results = detect_objects(model, INPUT_IMAGE)

    boxes = extract_boxes(results)

    image = cv2.imread(str(INPUT_IMAGE))
    if image is None:
        raise FileNotFoundError(f"画像が読み込めません: {INPUT_IMAGE}")

    annotated_image = draw_boxes(image, boxes)

    save_image(annotated_image, OUTPUT_IMAGE)

    print("検出数:", len(boxes))
    print("保存先:", OUTPUT_IMAGE)


if __name__ == "__main__":
    main()