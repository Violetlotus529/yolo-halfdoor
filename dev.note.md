- BASE_DIR とは？
(役割)プロジェクトのルートフォルダを保存する
ルートフォルダは一番上のフォルダの事(yolo-halfdoor)

- Path(__file__) とは？
今実行中のファイルの場所（Pathオブジェクト）
(例)/Users/ren/yolo-halfdoor/01_yolo_detect/main.py

- .resolve() とは？
相対ファイルを絶対パスへ変換(パソコンの最上位から書いた完全な住所に変換)
main.py
↓
/Users/ren/yolo-halfdoor/01_yolo_detect/main.py

- parent.parent とは？
親フォルダへ移動

main.pyから見てプロジェクトのルートフォルダ(yolo-halfdoor)へ戻るため。
そのルート基準で input と output を指定する。

main.py
↓ parent
01_yolo_detect
↓ parent
yolo-halfdoor ← BASE_DIR は yolo-halfdoor

- BASE_DIR / "input" / "sample.jpg" なぜ/で区切る？
Pathlibでは/がパス結合(yolo-halfdoor/input/sample.jpgになる)

- MODEL_NAME はなぜ必要？
モデル名で管理するため（変更が楽）

- model = YOLO(MODEL_NAME) とは？
学習済みAIを読み込む

- results とは？
YOLOの生データ

- result.boxes
物体情報だけ取り出す

- results = model(image_path) とは？
画像をAIへ渡す → 結果が返る → resultsに入れる

画像1枚
↓
results[0]
↓
その画像で見つかった物体一覧
↓
for box in result.boxes(検出された物体を1個ずつ取り出す。車、人、犬など)

- result = results[0] とは？
１枚目の結果が返る resultsはリストだから

- result.boxes とは？
検出された物体一覧

(車、人、犬)
 ↓
boxes
├─ 車
├─ 人
└─ 犬

- x1,y1,x2,y2 = box.xyxy[0] とは？
YOLOの座標取得
box.xyxy → [[100, 50, 300, 200]]

- [0] とは・
最初のデータを取る

- confidence とは？
信頼度 (0.95 → 95%)

- class_id とは？
物体番号

0 = person
2 = car
16 = dog   など

- box.~って何？
boxの属性。boxが持っている情報を取得する

- int とは？
整数

- fload とは？
小数

- confidence と class_id を2回定義される理由は？
(1回目)confidence = box.conf[0] → YOLO結果から取得
(2回目)confidence = box["confidence] → 辞書から取り出す

- conf とは？
confidence（信頼度）の略

- cv2.rectangle とは？
四角を描く (画像へ短形描画)

- image とは？
画像データ

- (x1, y1),(x2, x2) とは？
四角の左上と右下。

(x1,y1)
  ┌──────┐
  │      │
  └──────┘
       (x2,y2)

- cv2.rectangle(..., 2) ２とは？
線の太さ

- labelとは？
表示文字列 

- .2f とは？
小数点2桁まで

- annotated_image とは？
注釈付き画像

元画像
↓
四角描画
↓
annotated_image

- len とは？
個数

- box とは？
物体１個

- boxes とは？
物体の座標情報一覧

- crops とは？
座標を使って切り出した画像一覧

- crop_image とは？
切り出し画像１枚(元画像 → 車領域だけを切り出した画像)

- save_cropになった理由
保存する画像が複数枚になったため(各領域の画像を切り出すため。犬、車)

- OUTPUT_DIR → output/crops

- output_path = output_dir / f"crop_{index}.jpg"
(１周目) output/crops/crop_0.jpg
(２周目) output/crops/crop_1.jpg
(３周目) output/crops/crop_2.jpg

- for index, crop_image in enumerate(crops): とは？
index      = 何番目か
crop_image = その画像

- enumerate() とは？
番号を生成する
for item in enumerate(data)
↓
(0, data1)
(1, data2)
(2, data3)

- image[y1:y2, x1:x2]になる理由
OpenCVの画像は image[行, 列] で取り出すため

行 = y座標
列 = x座標

y方向を切る
↓
x方向を切る

- NumPy配列とは？
大量の数値を表のように管理するデータ
（写真を数値の集まりとして認識する）


- class_idはどこで決められているか？
YOLOが返すresultsデータに入っている
box.cls内

- continue とは？
ループ処理で指定したもの以外は飛ばす処理

- image_path.stem とは？
ファイル名だけ取得する機能

image_path が input/car1.jpg の場合
 ↓
image_path.stem = car1

- image_paths とは？
画像一覧
image_paths = get_image_paths(INPUT_DIR)
[
    Path("car1.jpg"),
    Path("car2.jpg"),
    Path("car3.jpg")
]

- image_path とは？
今処理中の１枚
for image_path in image_paths:
(１周目)image_path = path("car1.jpg)

