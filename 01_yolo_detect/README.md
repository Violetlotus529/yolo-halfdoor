# 01_yolo_detect 設計書

```python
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
```

## 概要

YOLOの学習済みモデルを利用し、画像内の物体を検出する。

本ステップでは物体の分類精度や学習は行わず、

```text
画像
↓
YOLO
↓
座標取得
```

の流れを理解することを目的とする。

---

# 目的

YOLOが返す検出結果から

```text
物体の位置
```

を取得できるようになる。

最終的に半ドア判定PoCで利用する

```text
ドア位置の自動取得
```

の基礎となる。

---

# 入力

## sample.jpg

```text
input/sample.jpg
```

物体が写っている画像。

---

# 出力

## result.jpg

```text
output/result.jpg
```

検出された物体へ矩形を描画した画像。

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
矩形描画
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
│
└── 01_yolo_detect/
    └── main.py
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

検出結果から座標を取り出す。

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

## draw_boxes()

### 役割

画像へ矩形を描画する。

### 入力

```text
image
boxes
```

### 出力

```text
annotated_image
```

---

## save_image()

### 役割

結果画像を保存する。

### 入力

```text
annotated_image
```

### 出力

```text
output/result.jpg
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
rectangle
↓
result.jpg
```

---

# 重要概念

## YOLO

物体検出AI。

画像内の物体位置を返す。

---

## 学習済みモデル

事前学習済みのAI。

今回は学習を行わない。

利用のみ行う。

---

## 推論

```text
画像
↓
AI
↓
結果取得
```

の処理。

---

## results

YOLOの推論結果。

---

## boxes

検出された物体の情報。

主に利用する情報。

```text
x1
y1
x2
y2
```

---

## xyxy形式

座標の表現方法。

```text
左上(x1,y1)
↓
右下(x2,y2)
```

例

```text
x1=100
y1=50

x2=300
y2=200
```

---

# 本ステップで学ぶこと

```text
YOLOとは何か

推論とは何か

結果はどこに入るのか

座標はどこから取得するのか

画像に矩形を描く流れ
```

---

# 本ステップで学ばないこと

```text
YOLO学習

ラベル作成

データセット作成

mAP

Precision

Recall

モデル最適化
```

不要。

まずは

```text
画像
↓
YOLO
↓
座標取得
```

を理解することを最優先とする。
