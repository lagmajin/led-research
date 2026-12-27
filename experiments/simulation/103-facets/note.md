# 103 店舗で微細反射と撮影系の影響を分ける

## 問い
空間配光、視覚・カメラ応答。瓶と木部に小さな反射点が生じる条件と、撮像後までその差が残る条件を検査する。分類 B・C・E。

## 前提
実験100の斜め棚、実験98の球殻と同じ分光条件、同じカメラと3800 K順応、線形HDR・1920×1080、深度16、各32 spp×8、同じ乱数列、表示用平滑化なし。Mitsubaの既存BSDFを使い、静止画の世界座標を回して区切った格子セルごとにハッシュで接線方向の法線を固定する。瓶のdry境界は0.60 mm、150/1024のセルで2成分を各±0.033の範囲、家具は0.85 mm、210/1024のセルで各±0.105、同じセルのprincipled粗さを最大0.095にする。既存法線に加算後正規化。発光項なし。係数は見え方の試験値。家具メッシュ単位なので金具も含み、瓶の乾いた内面にも効く。実測の材質分布や幾何学的な自己遮蔽は再現していない。

### データの帰属と変換
Miroslav Zabic, Michel Reifenrath, Charlie Wegner, Hans Bethge, Timm Landes, Sophia Rudorf, Dag Heinemann (2024), [PSF Estimation Hyperspectral Imaging Data](https://doi.org/10.25835/yu47lho4), LUIS, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[データ配布](https://data.uni-hannover.de/dataset/psf-estimation-hyperspectral-imaging-data)の psfs_measured.tif から630、550 nmのフレームを各6×8個の20×20タイルに分け measured.npz に収録。推定版とは別。[測定論文](https://www.nature.com/articles/s41598-024-84790-6)のHAIP BlackBoxは640×480の走査式撮像系。レンズ単体の応答ではない。500–1000 nm、1 nm刻みで500–525 nmは測定不良。青470 nmは範囲外。

[実装元](https://github.com/lagmajin/camera-research/blob/0107c164b5da842a16ee8e82b5ad9474ed323e23/experiments/pwm_rolling_shutter/pwm.cpp)を兄弟ディレクトリから直接includeし、代表波長、回折コア幅とblur_rgb_opticalを呼び出す。解析比較はF16・画素ピッチ18.75 µm。実測モードでは解析PSFを重ねず差し替える。測定の1画素を出力1画素、画面の相対位置で格子を対応させた試験で、画角・センサー寸法を復元したものではない。重心を原点に合わせて色ずれを分離し、標準は630 nmを全色に使用。2波長案は630/550/550 nm。

[Imatestの実測](https://docs.imatest.com/2020.2/veilingglare)でCanon EOS 20D、24–70 mm f/2.8L USM、70 mm、F8、フィルターなしRAWのベイリンググレア比0.391%を広域成分の制約に使った。別の機種の測定で、同一レンズのPSF・散乱測定ではない。光学系とセンサーの寄与は未分離。

## 証明
B。各点像を総和1にして重心を双線形再配分で中央に置く。出力位置ごとに隣接する最大4個の畳み込みを双線形補間する。重みの和が1なので端複製で定数画像を保つ。場所依存のため任意画像の全光束保存は保証しない。広域散乱を (1−v)I+v mean(I) とすれば画面平均は保存され、均一白中の面積率 p の黒部と白部の比は v(1−p)/(1−vp)。p→0 で v となるため上記実測を v に用いる。これは角度分布やゴーストの反射経路を決定しない。

C・E。各パスのON−OFF差を x とし8組で平均。画素ごとの平均差二乗から不偏標本分散/8を引くと独立パスなら期待差の二乗を推定できる。領域平均後の平方根は近似。表示変換前のY、マスクは画素中心の一次光線。別途瓶はデルタ反射分岐を強制し縦光源に当たるかを判定。木部は上面で幾何鏡面方向のBSDF×余弦の第1波長を評価。いずれも画素積分した明るさと区別する。

## 数値検証
PSFのRMS半径の48点中央値は630 nmで2.876 px、550 nmで4.593 px。黒1画素を含む100×100の白で比0.39096%。格子重み、PSF重心、非負性、正規化を検査した。

|領域|画素数|生差RMS %|ノイズ推定 %|補正RMS %|Yの99%点の変化 %|
|---|---:|---:|---:|---:|---:|
|天板|66055|36.16|10.88|34.48|+101.95|
|棚の瓶|17832|14.72|13.51|5.83|−0.33|
|全体|2073600|1.42|0.57|1.30|−0.00011|

光学OFFでGlintのみ変更。RMSの分母はOFFの領域平均。木部の鏡面方向応答99%点は2.743→7.297。棚の縦光源に当たる中心光線は439→440本（15増、14減）。天板のYの99%点は全OFF 0.00022654、Glintのみ0.00045749、Glint＋共通PSF＋迷光0.00034312。瓶の見た目の改善は断定できない。

## 省略の効果
Glintの有無ごとに1回の線形画像を共有し、7種類の光学設定を比較する。各組で再描画する場合の14回を2回に削減。別途畳み込みと診断は必要。実行時間の削減率ではない。

## 限界・次の問い
2波長案は乳白球の縁が緑に偏った。別機種の測定を組み合わせた参考画像で、実機の検証には同一の光学系で青を含む波長別の点像、迷光、画角が必要。ノイズを反射点と誤認しないため次は瓶を近接撮影して標本を増やす。

再現には実験100の資産、指定のcamera-research、clang++を用意する。measure103.py はデータ再取得時のみ。測定ファイルは実験ディレクトリに同梱済み。

~~~powershell
$base=@('--globe98','full','--phase95','1','--counter','--design98','--shelf100','fold')
foreach ($k in 'off','on') {
 $extra=@()
 if($k -eq 'on'){$extra=@('--glint103')}
 python renderer/outdoor_neon88.py @base @extra --spp 32 --batch 8 --passes 8 --seed 231001 --output "renderer/output103-$k"
 python renderer/outdoor_neon88.py @base @extra --probe103 --output "renderer/output103-probe-$k"
}
python renderer/bridge103.py
python renderer/camera103.py
python renderer/view103.py
Copy-Item renderer/output103/measurements.json experiments/simulation/103-facets/
python experiments/simulation/103-facets/check.py
~~~
