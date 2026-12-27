# led-research と raytracing-research の共通シーン候補

[Benedikt Bitterli, Rendering resources (2016)](https://benedikt-bitterli.me/resources/) の配布版。今回確認した3アーカイブは同梱 LICENSE.txt で CC0。ほかの作品は個別確認する。Mitsuba 3 と pbrt v4 への変換は近似を含むと配布者が説明している。掲載画像との画素一致は合格条件にしない。

## 互換性確認

python renderer/bitterli135.py で配布元から取得し SHA-256 を確認する。アーカイブは renderer/output128/bitterli135/ 内に保存。既存のローカル設定で Mitsuba 3.10.0、cuda_ad_spectral、scene_v3.xml、seed 135、64 spp。元の画角・解像度・深度で有限な線形RGBのEXRを確認した。PNGは負値を表示時のみ0に丸め、各チャネルを x/(1+x) で圧縮してsRGB表示する。これは読込試験であり、収束参照ではない。

- [Cornell Box](https://benedikt-bitterli.me/resources/mitsuba/cornell-box.zip) は1024×1024、path、max_depth 65。左右の色移り、箱の接地影、間接光の収束。
- [Veach, MIS](https://benedikt-bitterli.me/resources/mitsuba/veach-mis.zip) は1280×720、path、max_depth 3。面光源3個と粗さが異なる4段の反射。光源サイズと粗さごとにハイライトの欠落と外れ値を比較する。
- [Water Caustic](https://benedikt-bitterli.me/resources/mitsuba/water-caustic.zip) は検査したZIPには scene_v0.6.xml のみ。変換仕様が決まるまで比較対象外。

## 比較方法の提案

両リポジトリで同じ入力ハッシュを使う。別形式のインポーターを使う場合はカメラ変換、放射輝度、法線、粗さ、屈折率、色変換を照合し、差分を記録する。照明を交換する実験は配布版の基準測定から分ける。

まず独立した高sppの線形EXRを作り、参照自体の分割差も記録する。同一sppと同一秒数を別々に評価し、複数seed、線形YのMAEとP99、全景と固定領域、GPU時間・準備時間・最大VRAMを残す。露出と現像条件を固定する。FHDの追加試験でも正方形は引き伸ばさない。
