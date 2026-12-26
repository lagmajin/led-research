# 管の輪郭とCC0家具の取り込みをどう改善するか

分類 A（座標変換とフィルター正規化）+ C（有限標本）+ E（帯域・再構成・実測ではない材質）。タグ: 分光光輸送、画素フィルター、色、形状。

## 問い

管の明るい斜め輪郭の階段を減らせるか。CC0モニター・ソファーの向きとテクスチャは意図した座標で入っているか。

## 前提

[実験76](../76-tube-hdr/note.md)の仮定した端部・むら・ガラスと分光光源を維持。形状は[MINT Desktop Computer Monitor](https://mint.gg/free-3d-models/desktop-computer-monitor)と[White Modern Sofa](https://mint.gg/free-3d-models/white-modern-sofa)のCC0モデル。元のモニター1台とソファーを置き換え、テクスチャは元GLBのbase colorのみ使用し、roughplasticの粗さ0.2・0.3を仮定。元の法線・粗さ・金属性マップ、実測材質・BRDFは未使用。ソファーは元の幅・床高さに合わせ、実測室を変更する。机と他の椅子は元の簡略モデル。窓は前回同様の理想薄板で、外景は黒。

カメラは従来室内とソファー近接の2視点。フィルターはFHD出力のbox（半幅0.5画素）と、Mitsuba 3.10 CUDAのgaussian（標準偏差0.6、半径2.4画素）を比較する。出力はHDR線形RGBを保存し、同じ露出20・輝度圧縮・色域写像でSDR画像にする。光源の実測配光・仮定のむらとHDR表示の限界は実験76を参照。

## 証明

モニターのローカル座標から室の座標への回転は `(x,y,z)→(x,−z,y)`。変換行列の転置積は単位行列、行列式は+1で鏡映を含まず、画面の+zは室内の−yを向く。glTFの元データのUVとtrimeshが返すUVを比較し、trimeshのVが `1−V` に変換されていることを検査する。Mitsubaのbitmapは左上が小さいV側なので、今回の2モデルではVをもう一度反転すれば元UVに戻る。ただしローダーと画像の規約が異なれば同じ処置を一般化できない。

正規化された線形フィルターは定数入力を保つ。連続1次元で周期fの正弦波を通すと振幅はフィルターのフーリエ変換の絶対値に比例する。gaussianの高周波減衰は階段状の縁を和らげるが、同時に細部もぼかし、画素値が物理的により正確とは限らない。

## 数値検証

`python experiments/simulation/77-antialias-assets/check.py` の出力。連続フィルターを高密度数値積分し、boxは厳密なsinc。gaussianは `max(exp(−x²/(2σ²))−exp(−8),0)`、σ=0.6、|x|≤2.4。単一軸の結果で、2D斜線の画像品質全般を表さない。

```text
frequency_cyc_per_pixel box_gain gaussian_gain gaussian_vs_box_percent
0.000 1.000000000 1.000000000 100.000000000
0.125 0.974495358 0.895410065 91.884487369
0.250 0.900316316 0.642317426 71.343528372
0.500 0.636619772 0.169286864 26.591518485
1.000 0.000000000 0.000827538 nan
gaussian_sigma_pixels 0.6 gaussian_radius_pixels 2.4 box_radius_pixels 0.5
monitor_rotation_determinant 1.000000000 forward 0.0 -1.0 0.0
```

0.5 cycles/pixelで振幅が0.636619772から0.169286864になるが、これは対象周波数の理論比較。`renderer/office_filter_check.py` はGPUのgaussian評価4097点と上の式の最大差9.903172659698e-08を確認。`renderer/office_uv_check.py` は2モデルのGLBのUVをtrimeshと照合し、V反転後の最大差0、Mitsubaの2×2画像左上のサンプルが赤であることを検証する。

Gaussianを用いたFHD 1024 spp×4 seedの画像について、独立した2048 spp群同士の輝度差RMSEを対象画素の平均Yで割った値。`python renderer/office_quality_analysis.py` の出力。

```text
fluorescent paired_2048spp_difference_rmse_relative_y 0.046186590 mean_y 0.006241010803
neon paired_2048spp_difference_rmse_relative_y 0.063134786 mean_y 0.006588212507
lounge paired_2048spp_difference_rmse_relative_y 0.058971612 mean_y 0.002702949909
```

群差は合成画像の真値誤差ではなく、同一の領域・標本数に対するノイズの目安。ネオンの色域外マッピング、ガラスの仮定と発光面の分割誤差を含まない指標。

蛍光管を含む固定領域の2048 spp・同じseedの比較 `python renderer/office_filter_compare.py`。上下隣接画素の線形Yの絶対差で、ジャギーだけを測る指標ではなく、フィルターのぼけと乱数差も含む。

```text
box crop_y_mean 0.052662466241 mean_abs_vertical_difference 0.008170964693 max_vertical_difference 0.652876866379
gaussian crop_y_mean 0.052661506361 mean_abs_vertical_difference 0.007866281952 max_vertical_difference 0.401519204276
```

再生成した `renderer/output-quality-filter-compare/crop.png` では階段がなだらかになる一方で縁もぼける。画像そのものはリポジトリへ同梱しない。

## 省略の効果

boxの半幅0.5画素に対しgaussianの半幅は2.4画素。boxを使えば画素の再構成範囲は狭くなるが上記の高周波はより残る。画素処理量やGPU時間の短縮率は計測していない。ソファー1点の置換は他の家具や元の測定室と切り替え可能にし、全家具を一度に変えた場合の原因切り分けを避ける。

## 限界・次の問い

ガウシアンは輪郭を柔らかくするフィルターで、有限解像度や発光面の分割を完全に解消しない。今回の素材はCC0形状・RGB色であって実測分光反射率ではない。ソファーの元マテリアルの法線・粗さ・金属性は未使用で、残りの机と椅子は簡略モデル。モニターの画面表示や同じ物理オフィスでの実写照合も未実施。次は椅子や机のCC0候補の寸法・配置・材質を確かめ、画像ノイズと色変化を独立に比較する。

次の候補として[CC0 Office Desk Chair](https://mint.gg/free-3d-models/office-desk-chair)と[CC0 Metal Office Desk](https://polyhaven.com/a/metal_office_desk)を確認した。両方とも未配置で、寸法、既存配置との衝突、テクスチャ座標と実測部屋への影響を別途検証する。
