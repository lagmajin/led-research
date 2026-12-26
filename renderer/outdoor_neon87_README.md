# 屋外ネオン: CC0材質と水たまりの照り返し

実験86のオフィスとは別の屋外ネオンを発展させたシーン。前のファイルや結果は変更しない。[Poly Haven Brick Wall 02](https://polyhaven.com/a/brick_wall_02)（Dimitrios Savva、CC0）の2Kカラー・粗さ・法線を外壁のprincipled材質へ、[Asphalt 02](https://polyhaven.com/a/asphalt_02)（Rob Tuytel、CC0）の2Kカラー・法線を路面へ適用。路面のroughness .11 は仮定。カラー画像はRGBテクスチャであり、スペクトル反射率の測定ではない。データは `python renderer/outdoor_neon87_fetch.py` で取得・SHA-256照合、ローカルに保存。アセットは同梱しない。

建物、棚、窓枠、ネオン管、光源配置は自作の概形。窓は厚み・吸収なしの理想薄膜ガラス（IOR 1.52）、室内は仮定した暖色の発光面。大小の不規則な水たまりは自作の三角形面に粗いプラスチックBRDFを当てた**演出的な近似**で、水膜の屈折率、厚み、波、道路の実測BRDFは未再現。[Poly Haven Cobblestone Street Night](https://polyhaven.com/a/cobblestone_street_night)（Greg Zaal、CC0）の夜景HDRIを2Kで使用し、光強度は0.0001倍の見た目上の設定。写真背景と自作建物の位置・時刻・露出は同じ実写場面ではなく、背景と前景の幾何にも不整合がありうる。

ネオンは前実験と同じGetty相対SPD、CIE 1931 2°の1 nm表、380–730 nm。円筒面の光束合計1200 lmは仮定で、管形状・電極・ガラス・空間配光も実物測定ではない。赤のsRGB領域外成分、表示上のクリップ、HDRIからの色変換と相対露出があり、撮影実写や肉眼の視覚効果の検証ではない。ノイズフィルタは使わず線形EXRも保存する。

## 描画と比較

Mitsuba CUDA spectral、RTX 4070 Ti、1920×1080、1024 spp×8 seed（8721–8728）、深度16。前処理・読み込み・画像書き出しを除いた8回の描画時間合計42.551秒、1回5.1–6.1秒（負荷・JIT等に依存）。各画素の線形Yが参照で1e−7〜0.001の領域（99.42%）で、前半の1024/2048/4096 sppを独立の後半4096 sppと比較した相対RMSEはそれぞれ0.075570、0.060939、0.049363。参照も有限サンプルで真値ではない。

光源保護付き3×3中央値を前半4096 sppにかけると、同参照との差は0.074011になり、未処理の0.049363より悪化した。細い反射やレンガの模様への影響もあるため今回のビューアには採用しない。画像は固定倍率1000でsRGB表示、線形EXRとは区別。1K・8K sppの2画像とネオン消灯を切り替え可能。

ネオン点灯・消灯を同じ残り条件で1024 spp×4 seed（8721–8724）で描画し、画素x=400–1499、y=930–1079の水たまり近傍の線形Yを比較。点灯時0.000024870857965、消灯時0.000008140745388、対応seed差の平均0.000016730112577、4組の差からの標準誤差0.000000002778565。単位は相対値でcd/m²ではなく、ネオンの直接像・鏡面・間接光を含む領域の変化。受光面の実測や分離した鏡面AOVではない。同一seedでも発光体変更により乱数消費は完全には対応しない。

## 再現

```
python renderer/lamp_spectra_fetch.py
python renderer/outdoor_neon87_fetch.py
python renderer/outdoor_neon87.py --width 1920 --height 1080 --spp 1024 --passes 8 --seed 8721 --output renderer/output-outdoor87-hdri
python renderer/outdoor_neon87.py --width 1920 --height 1080 --spp 1024 --passes 4 --seed 8721 --no-neon --output renderer/output-outdoor87-noneon4
python renderer/outdoor_neon87_viewer.py
```

描画側は既存の出力フォルダを上書きせず停止する。ビューアは固定フォルダ内の生成物を上書きする。Numpy、trimesh、SciPy、Pillow、Mitsuba 3 CUDAが必要。近接配光・照度・実写の公開資料探索は[調査メモ](../research/87-nearfield-data.md)に記載する。
