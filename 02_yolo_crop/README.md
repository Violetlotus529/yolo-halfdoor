# 02_yolo_crop 設計書

```python
from pathlib import Path

import cv2
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_IMAGE = BASE_DIR / "input" / "sample.jpg"
OUTPUT_DIR = BASE_DIR / "output" / "crops"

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


def save_crops(crops, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    for index, crop_image in enumerate(crops):
        output_path = output_dir / f"crop_{index}.jpg"
        cv2.imwrite(str(output_path), crop_image)


def main():
    model = load_model()

    results = detect_objects(model, INPUT_IMAGE)

    boxes = extract_boxes(results)

    image = cv2.imread(str(INPUT_IMAGE))
    if image is None:
        raise FileNotFoundError(f"画像が読み込めません: {INPUT_IMAGE}")

    crops = crop_objects(image, boxes)

    save_crops(crops, OUTPUT_DIR)

    print("検出数:", len(boxes))
    print("切り出し数:", len(crops))
    print("保存先:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
```
## 概要

YOLOで検出した物体の座標を利用し、

```text
画像
↓
物体検出
↓
座標取得
↓
切り出し
↓
保存
```
```text
sample.jpg
↓
YOLO
↓
boxes
[
  車の座標,
  人の座標,
  犬の座標
]
↓
crop_objects()
↓
座標を使って切り出し
↓
crops
[
  車画像,
  人画像,
  犬画像
]
↓
save_crops()
↓
crop_0.jpg
crop_1.jpg
crop_2.jpg
```
を行う。

本ステップでは物体判定は行わない。

YOLOが返した座標を利用してROIを自動生成することが目的。

---

# 目的

YOLOの検出結果から

```text
x1
y1
x2
y2
```

を取得し、

対象物のみを画像として切り出せるようになる。

半ドア判定PoCでは、

```text
ドア位置検出
↓
ドア領域切り出し
↓
OpenCV解析
```

へ発展させるための基礎となる。

---

# 入力

## sample.jpg

```text
input/sample.jpg
```

物体が写った画像。

---

# 出力

## crop_0.jpg

```text
output/crops/crop_0.jpg
```

検出物体1件目。

---

## crop_1.jpg

```text
output/crops/crop_1.jpg
```

検出物体2件目。

---

## crop_n.jpg

```text
output/crops/
```

検出された物体数だけ保存する。

---

# 処理フロー

```text
画像読み込み
↓
YOLOモデル読み込み
↓
推論実行
↓
検出結果取得
↓
座標取得
↓
ROI切り出し
↓
画像保存
```

---

# フォルダ構成

```text
yolo-halfdoor/
│
├── input/
│   └── sample.jpg
│
├── output/
│   └── crops/
│
├── 01_yolo_detect/
│
└── 02_yolo_crop/
    ├── main.py
    └── README.md
```

---

# 関数一覧

## load_model()

### 役割

YOLO学習済みモデルを読み込む。

### 入力

なし

### 出力

```text
model
```

---

## detect_objects()

### 役割

画像に対して推論を実行する。

### 入力

```text
model
image_path
```

### 出力

```text
results
```

---

## extract_boxes()

### 役割

検出結果から座標を取得する。

### 入力

```text
results
```

### 出力

```text
boxes
```

内容

```text
x1
y1
x2
y2
```

---

## crop_objects()

### 役割

座標を利用して画像を切り出す。

### 入力

```text
image
boxes
```

### 出力

```text
crop_image
```

---

## save_crop()

### 役割

切り出した画像を保存する。

### 入力

```text
crop_image
index
```

### 出力

```text
crop_0.jpg
crop_1.jpg
...
```

---

# データの流れ

```text
sample.jpg
↓
YOLO
↓
results
↓
boxes
↓
crop
↓
crop_0.jpg
```

---

# 重要概念

## ROI

Region Of Interest

注目領域。

OpenCVでは人が決めていた。

```text
image[y1:y2, x1:x2]
```

---

今回は

```text
YOLO
↓
自動取得
```

になる。

---

## 座標

YOLOは

```text
x1
y1
x2
y2
```

を返す。

---

例

```text
x1 = 100
y1 = 50

x2 = 300
y2 = 200
```

---

## 画像切り出し

OpenCVで学習済み。

```text
image[y1:y2, x1:x2]
```

を利用する。

---

# OpenCV版との違い

## OpenCV版

```text
人
↓
ROI決定
↓
切り出し
```

---

## YOLO版

```text
YOLO
↓
ROI決定
↓
切り出し
```

---

# 本ステップで学ぶこと

```text
YOLO座標の使い方

座標から画像を切り出す方法

検出物体ごとの保存方法

複数物体への対応
```

---

# 本ステップで学ばないこと

```text
YOLO再学習

アノテーション

データセット作成

半ドア判定

閾値調整
```

不要。

まずは

```text
YOLO
↓
座標取得
↓
切り出し
```

を理解することを最優先とする。
