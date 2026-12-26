# 91 手曲げ管、分光照明と瓶の中身

## 再現

[90の素材準備](shop90.md)に続けて実行。Mitsuba CUDA spectral、volpath、最大深度16、1920×1080。出力先が既にあると描画は停止する。GPUのOptiXデノイザーは比較画像に使用する。

```
python renderer/shop91_fetch.py
python renderer/shop91_inputs.py
python renderer/outdoor_neon88.py --artisan --spp 256 --passes 4 --seed 9101 --output renderer/output91-night
python renderer/outdoor_neon88.py --artisan --bottles --spp 128 --passes 4 --seed 9101 --output renderer/output91-liquid
python renderer/outdoor_neon88.py --artisan --counter --spp 128 --passes 4 --seed 9101 --output renderer/output91-room
python renderer/outdoor_neon88.py --artisan --straight --bright-ends --spp 32 --seed 9101 --output renderer/output91-control
python renderer/outdoor_neon88.py --artisan --bright-ends --spp 32 --seed 9101 --output renderer/output91-bend
python renderer/outdoor_neon88.py --artisan --spp 32 --seed 9101 --output renderer/output91-ends
python renderer/shop91_view.py
```

## 形状と減光を分離する

[Gettyの製作資料](https://www.getty.edu/publications/neon/chapter-01/)と[保存資料の sputtering の説明](https://www.getty.edu/publications/neon/_assets/downloads/neon.pdf)にある手加工と電極物質の内壁への付着を参考にした。付着で管端が暗くなり得る。全ての電極が同じ形に暗くなるとはいえない。90の正弦進行波は使わず、実測管形状がないため以下は感度試験である。

* 各折線を最大7 mm間隔で標本化。軸を平滑化し、seed 91 の三次スプラインで面内・奥行き・半径を変える。制御点の振幅は9 mm、6 mm、半径16 mmの8.5%。制御点間はオーバーシュートし得る。--straight は平滑化と変形を止める。
* 一様な薄い体積発光の正面平均は、断面積を投影幅で割ると半径に比例する。これを側面ランバート発光の変調に近似。実際の電流密度変化や斜め方向の管内光路は解かない。
* 各線の両端と閉ループの継ぎ目を仮の電極位置とする。端からの距離 x と幅 w に対して透過率 exp(−4.8 exp(−(x/w)²))、両端のうち x/w が小さい側を使用。w は38～93 mmで、半減距離は w√ln(4.8/ln2)。[検算](../experiments/simulation/91-glass-liquid/check.py)では38 mmなら52.86 mm、93 mmなら129.37 mm。検算の1 m直管では両端の透過率を掛けた。中央での重なりはこの長さでは無視できるが、短い線では一致しない。--bright-ends は減光を止める。
* 10段階への量子化は最暗部をゼロにする。全側面の積分を4400 lmに揃えるため、減光による器具全体の光束低下は評価できない。端子金属、背面への折返しや配線、封入ガラスは省略した。Getty相対SPDとCIE 1931 2°、380～730 nmの1 nm格子は90と共通。

## ガラスを通過した距離

[Poly Havenのボトル](https://polyhaven.com/a/wine_bottles_01)に元から内壁がある。90では面ごとに一定の透過色を掛けた。今回は内外の形状を維持し、内壁の液面下をガラスと液体の共有境界に変更した。付属する重複した液体形状は不使用。切断面を水平方向に閉じ、ガラスと液体が正の体積を持つ閉メッシュであること、上面の法線方向を検査する。モデルの緑・透明・黄・橙の順で液面高208、154、188、131 mm、計算体積は約700、640、616、444 mL。これは仮定した充填量である。

境界は空気1、ガラス1.52、液体1.345。内部は散乱なしの均質吸収媒質。波長360、477.5、595、712.5、830 nmで係数を与え、端では隣の係数を複製。各値は shop91.py の bottle に m⁻¹ で明記した。液色と係数は仮定。屈折率の分散、気泡、メニスカス、実測透過率は未導入。[共有境界の誤差検算](../experiments/simulation/91-glass-liquid/note.md)。

## 追加の改善と根拠

* 吊り灯に[CIE標準光源A](https://files.cie.co.at/Publications-datasets/CIE_std_illum_A_1nm.csv)、天井と棚に[HdMのKF55の相対分光データ](https://www.hdm-stuttgart.de/open-film-tools/english/cinelight_spectra/OFTP_full-sample-package_v2.zip)を使用。380～780 nm、1 nm補間でのxyは (0.44758, 0.40745)、(0.31189, 0.32338)。各SPDの明所視加重平均を吊り灯0.022、天井0.0026、棚0.0135に設定。これは混合照明の比較条件。実店舗の光量、器具の実測配光や発光面の輝度画像ではない。
* [Brick Wall 02](https://polyhaven.com/a/brick_wall_02)の変位マップを使い奥壁・内側壁・正面上部を三角形化。2 m幅を基準に高さの微分 g と法線から得る傾き s の二乗誤差を最小にする倍率は Σgs/Σg²。全域の水平と垂直は0.02508、0.02891 m/単位で、平均を使用。上半分で合わせ下半分で検査した傾きRMSは平面からの比較で水平0.12585→0.07918、垂直0.13216→0.06096。法線と変位の整合の検査であり、実測寸法や最終メッシュでの陰影の検証ではない。格子は約9 mm、外壁の横のみ約18 mm。法線マップを重ねて同じ凹凸を二重には使わない。
* [89の木製家具](shop89.md)にglTFの粗さと法線を使用。ガラスと木の反射は光輸送で計算し、反射の一括増幅、接触影の描き足し、ボトルの無作為な配置変更、葉の未測定透過、レンズの追加効果は見送った。ネオン以外の発光面は依然一様。測定と室内実写の対応は[資料調査](../research/91-nearfield.md)を参照。

## 出力と確認

output91-night/viewer.html で3視点と低露出の管を切り替える。街路1024 spp、瓶と室内各512 spp。CUDA描画区間の合計は順に258.27、158.16、90.42秒。実験90とサンプル数・積分器・光源が異なる。起動、形状準備、保存と表示処理は含まない。

EXRは各4パスの符号付き線形RGB平均。表示は90の高輝度圧縮を引き継ぎ、散乱は既定でオフ。既定の孤立点抑制はパス別RGB最大値の首位が次点（下限1e−6）の4倍を超すと、そのパスのRGBをまとめて除く。まれな真の光路も落とし得る有偏な表示処理。前半3パスを第4パスと比べた街路の線形RGB RMSEは単純平均2.256e−5、抑制あり2.211e−5。別試験で前半2パスを後半2パスと比べると単純平均1.938e−5、OptiX使用2.076e−5。どちらも参照のRGB最大値が1e−5超0.002未満の画素のみ。参照も有限標本で、分割の違う数値の大小は比較しない。実測画像に対する誤差ではない。

compare.png は上から基準、曲げ・管径変化、さらに端部減光を追加した3条件。同じseed、32 spp、赤成分だけでなく全色を倍率46・散乱なしで表示。光束は条件ごとに揃えたため、暗部の外側にも再規格化の影響がある。
