# データの出典と加工

`render_light_blue.csv` は Christian Schläger, Dennis Bredemeier, Arne Dittrich, Jan Hendrik Pfau, Rolf Brendel (2026), [Spectral BRDF measurements and fitted reflection model parameters of ten urban materials, version 2.0](https://doi.org/10.25835/aq5cdmx7) の `brdf_data_spectral.csv` から `render_light_blue` の行だけを抽出し CSV として再出力したもの。試料名・角度・波長列の数値は変更していない。出典のライセンスは [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。改変点は上記の行抽出と CSV 書き直し。抽出ファイル SHA-256 `1c4aacbf15fae37302c4bee47cf263b82f490a37b142b4aca6497a0af31fe853`。測定は ISFH、単位 sr⁻¹。

配光は Artcolor の [AS2835-12V-120-5mm-3000K](https://artcolorled.com/photometry/AS2835-12V-120-5mm/AS2835-12V-120-5mm-3000K.ies)。[メーカーの説明](https://artcolorled.com/blog/what-is-an-ies-file)は1 m 試料をゴニオフォトメータで測定したと記す。IES ヘッダには測定日 2026-05-07 と EVERFINE GO-2000B を記載。独立試験機関および再配布ライセンスは確認できず、IES はリポジトリに含めない。公式から取得した元ファイルの SHA-256 は `19379f09ba1ae443e00b9b82bbd9f6f46c94d8f3bfe84f0a13b96def5f759fcf`。
