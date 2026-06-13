# 04_yolo_batch 設計書
```python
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


def crop_objects(image, boxes):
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
        raise FileNotFoundError(f"画像が読み込めません: {image_path}")

    crops = crop_objects(image, boxes)

    image_name = image_path.stem
    save_crops(crops, OUTPUT_DIR, image_name)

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
```
## 概要

inputフォルダ内の複数画像に対してYOLO推論を実行する。

これまでの学習では1枚の画像のみを処理していたが、本ステップでは複数画像を自動処理する。

---

## 目的

複数画像をまとめて処理できるようになる。

半ドア判定PoCでは、

```text
現場画像収集
↓
数百枚の画像処理
↓
結果保存
```

が必要になるため、その基礎を学ぶ。

---

## 入力

```text
input/
├── car1.jpg
├── car2.jpg
├── car3.jpg
...
```

複数画像。

---

## 出力

```text
output/batch_crops/
├── car1_crop_0.jpg
├── car2_crop_0.jpg
├── car3_crop_0.jpg
...
```

画像ごとの切り出し結果。

---

## 処理フロー

```text
inputフォルダ取得
↓
画像一覧取得
↓
1枚ずつ処理
↓
YOLO推論
↓
座標取得
↓
ROI切り出し
↓
保存
```
```text
main
↓
load_model
↓
get_image_paths
↓
for image_path
    ↓
    process_image
        ↓
        detect_objects
        ↓
        extract_boxes
        ↓
        crop_objects
        ↓
        save_crops
    ↑
次の画像へ
```

---

## フォルダ構成

```text
yolo-halfdoor/
├── input/
│   ├── car1.jpg
│   ├── car2.jpg
│   └── car3.jpg
│
├── output/
│   └── batch_crops/
│
└── 04_yolo_batch/
    ├── main.py
    └── README.md
```

---

## 関数一覧

### load_model()

YOLOモデルを読み込む。

入力

```text
なし
```

出力

```text
model
```

---

### get_image_paths()

inputフォルダ内の画像一覧を取得する。

入力

```text
input_dir
```

出力

```text
image_paths
```

内容

```text
car1.jpg
car2.jpg
car3.jpg
...
```

---

### detect_objects()

YOLO推論を実行する。

入力

```text
model
image_path
```

出力

```text
results
```

---

### extract_boxes()

座標情報を取得する。

入力

```text
results
```

出力

```text
boxes
```

---

### crop_objects()

検出領域を切り出す。

入力

```text
image
boxes
```

出力

```text
crops
```

---

### save_crops()

切り出した画像を保存する。

入力

```text
crops
image_name
```

出力

```text
car1_crop_0.jpg
car1_crop_1.jpg
...
```

---

## データの流れ

```text
input/
↓
get_image_paths()

[
 car1.jpg,
 car2.jpg,
 car3.jpg
]

↓
for image_path

↓
YOLO

↓
boxes

↓
crop

↓
save
```

---

## 重要概念

### glob()

フォルダ内のファイル一覧を取得する。

例

```python
INPUT_DIR.glob("*.jpg")
```

意味

```text
jpgファイル全部取得
```

---

### image_path

現在処理中の画像。

例

```text
car1.jpg
```

---

### image_name

ファイル名部分。

例

```text
car1
```

保存時の名前に利用する。

---

### バッチ処理

複数データを自動で処理する方式。

例

```text
1枚処理
↓
次
↓
次
↓
次
```

---

## 03_yolo_filterとの違い

### 03_yolo_filter

```text
画像1枚
↓
処理
```

### 04_yolo_batch

```text
画像複数枚
↓
自動処理
```

---

## 本ステップで学ぶこと

```text
glob()

複数ファイル取得

forによる画像ループ

ファイル名操作

大量画像処理
```

---

## 本ステップで学ばないこと

```text
YOLO再学習

アノテーション

半ドア判定

モデル評価
```

---

## 今回の到達目標

```text
inputフォルダ
↓
画像一覧取得
↓
全画像を自動処理
↓
crop保存
```

ここまでできれば完了。
