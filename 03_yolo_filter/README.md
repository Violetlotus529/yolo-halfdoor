# 03_yolo_filter 設計書

```python
from pathlib import Path

import cv2
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_IMAGE = BASE_DIR / "input" / "sample.jpg"
OUTPUT_DIR = BASE_DIR / "output" / "filtered_crops"

MODEL_NAME = "yolov8n.pt"

TARGET_CLASS_IDS = [2]  # car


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
        class_id = int(box.cls[0])

        if class_id not in target_class_ids:
            continue

        boxes.append({
            "x1": int(x1),
            "y1": int(y1),
            "x2": int(x2),
            "y2": int(y2),
            "confidence": float(confidence),
            "class_id": class_id,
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
        output_path = output_dir / f"car_{index}.jpg"
        cv2.imwrite(str(output_path), crop_image)


def main():
    model = load_model()

    results = detect_objects(model, INPUT_IMAGE)

    boxes = extract_filtered_boxes(results, TARGET_CLASS_IDS)

    image = cv2.imread(str(INPUT_IMAGE))
    if image is None:
        raise FileNotFoundError(f"画像が読み込めません: {INPUT_IMAGE}")

    crops = crop_objects(image, boxes)

    save_crops(crops, OUTPUT_DIR)

    print("対象クラス:", TARGET_CLASS_IDS)
    print("抽出数:", len(boxes))
    print("切り出し数:", len(crops))
    print("保存先:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
```

## 概要

YOLOで検出した物体の中から、指定したクラスだけを残す。

今回は例として、

```text
car
```

だけを対象にする。

---

## 目的

YOLOの検出結果から不要な物体を除外し、必要な物体だけを切り出して保存する。

半ドア判定PoCでは、

```text
画像入力
↓
YOLO検出
↓
必要な対象だけ残す
↓
ROI切り出し
↓
OpenCV判定
```

へつなげる。

---

## 入力

```text
input/sample.jpg
```

---

## 出力

```text
output/filtered_crops/car_0.jpg
output/filtered_crops/car_1.jpg
...
```

---

## 処理フロー

```text
画像読み込み
↓
YOLOモデル読み込み
↓
推論実行
↓
検出結果取得
↓
class_id確認
↓
指定クラスだけ抽出
↓
座標取得
↓
ROI切り出し
↓
画像保存
```

---

## フォルダ構成

```text
yolo-halfdoor/
├── input/
│   └── sample.jpg
├── output/
│   └── filtered_crops/
└── 03_yolo_filter/
    ├── main.py
    └── README.md
```

---

## 関数一覧

### load_model()

YOLO学習済みモデルを読み込む。

入力:

```text
なし
```

出力:

```text
model
```

---

### detect_objects()

画像に対して推論を実行する。

入力:

```text
model
image_path
```

出力:

```text
results
```

---

### extract_filtered_boxes()

検出結果から、指定したクラスだけを抽出する。

入力:

```text
results
target_class_ids
```

出力:

```text
boxes
```

boxes の内容:

```text
x1
y1
x2
y2
confidence
class_id
```

---

### crop_objects()

抽出した座標を使って画像を切り出す。

入力:

```text
image
boxes
```

出力:

```text
crops
```

---

### save_crops()

切り出した画像を保存する。

入力:

```text
crops
output_dir
```

出力:

```text
car_0.jpg
car_1.jpg
...
```

---

## データの流れ

```text
sample.jpg
↓
YOLO
↓
results
↓
result.boxes
↓
class_idで絞り込み
↓
filtered boxes
↓
image[y1:y2, x1:x2]
↓
crops
↓
output/filtered_crops/
```

---

## 重要概念

### class_id

YOLOが検出した物体の種類を表す番号。

例:

```text
0 = person
2 = car
```

今回は `class_id == 2` の物体だけを残す。

---

### target_class_ids

残したいクラスID一覧。

例:

```python
TARGET_CLASS_IDS = [2]
```

意味:

```text
carだけ残す
```

---

### フィルタ処理

検出された物体をすべて使うのではなく、条件に合うものだけ残す処理。

例:

```text
person → 捨てる
car    → 残す
dog    → 捨てる
```

---

## 02_yolo_cropとの違い

### 02_yolo_crop

```text
検出された物体を全部切り出す
```

### 03_yolo_filter

```text
指定した物体だけ切り出す
```

---

## 本ステップで学ぶこと

```text
class_idの使い方
条件分岐による検出結果の選別
必要な物体だけを切り出す流れ
```

---

## 本ステップで学ばないこと

```text
YOLO再学習
半ドア専用モデル作成
アノテーション
mAP評価
OpenCV判定連携
```

---

## 今回の到達目標

```text
YOLOで検出
↓
class_idを見る
↓
carだけ残す
↓
car領域だけ保存
```

ここまでできれば完了。
