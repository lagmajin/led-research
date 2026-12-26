# 実測BRDF・角度別窓透過・直射を使うオフィス

この画像は [IEA SHC Task 70 の参照オフィス](https://zenodo.org/records/20344638)（CC BY 4.0）の CAD、室内材質の実測分光反射率と器具配光をもとにした**仮想条件**である。[RGL](https://rgl.epfl.ch/pages/lab/material-database) の `colodur_kalahari_2a` は実測した別試料の塗料の加工済み分光BRDFで、室内の壁すべてに置き換えている。Lab 518 の実際の壁を測った BRDF とは主張できない。机・床の roughplastic 光沢も仮定である。

窓の可視帯域の方向依存は、同室窓のブラインドなし WINDOW/Klems **計算**行列から導出。法線入射の OPTICS 計算分光透過率との波長・角度の分離を仮定する。現地での角度別分光透過の測定ではない。窓の空間面は開口で、窓の反射・屈折・屋外建物を扱わない。全天に角度透過を掛けるので、窓以外に開口がある場面では正しくない。

天空は一様 D65、直射は D65 形状の方向光。窓方位270.8°に対し、太陽の仮定方位245°・高度35°は入射角42.481178675°で、透過は法線方向比0.884028283。現地緯度で成立する方向だが、天候・日時・日射量を測ったものではない。太陽・天空・器具の相対光量は仮定で、絶対照度の校正値ではない。LDT配光と蛍光灯スペクトルが同一個体の測定という保証もない。

[実写比較の調査](office_validation.md)にある公式写真は窓、机、モニターの配置を定性的に確認できるが、外景や家具の細部が異なり、カメラ、天候、照明設定が不明。写真・照度との数値誤差は未算出。500 lx は照度の目標であり測定値ではない。

RGL の加工済BRDFと同じ学習元RAW測定点の比較では、入出射角がいずれも0.0001°超かつ85°未満の2567構成について相対RMSE 0.0000212363303509、最大絶対差 0.000368965871 sr⁻¹（比較量は f_r cosθo）。法線を含む残りの条件では実行ごとに結果が揺れ、原因は未確認である。未測定角度での独立検証や Lab518 材質の実測比較ではない。データベースの欠測角は処理時に外挿される。詳細は `office_brdf_raw_check.py` と [RGL の説明](https://rgl.epfl.ch/pages/lab/material-database)。

## 再現

NumPy、Mitsuba 3.10、rhino3dm、CUDA が必要。Task70 の取得元とハッシュは `office_fetch.py`、RGL塗料の取得元とハッシュは `office_brdf.py` に記載。GPU の方向透過・BRDF 積分を確認し、16回を独立描画する。

```powershell
python renderer/office_fetch.py
python renderer/office_brdf.py
python renderer/office_directional_window_check.py
python renderer/office_directional_window_eval_check.py
python renderer/office_brdf_check.py
foreach ($seed in 220..235) {
  python renderer/office_v3.py --width 1920 --height 1080 --spp 2048 --depth 24 --seed $seed --output "renderer/output-office-v4-seed$seed"
}
$passes = foreach ($seed in 220..235) { "renderer/output-office-v4-seed$seed/room_linear.npy" }
python renderer/office_converge.py @passes --output renderer/output-office-v4-32768 --exposure 35
python renderer/view_display.py --input renderer/output-office-v4-32768/room_linear.npy --output renderer/output-office-v4-32768/display --exposure 35
python experiments/simulation/71-directional-window-brdf/check.py
```

RAW 照合には [RGL公開RAW pickle](https://d38rqfq1h7iukm.cloudfront.net/media/materials/colodur_kalahari_2a/colodur_kalahari_2a.pickle)（SHA-256 `73883f1949da6f78743ce87458fac1957fc7238dcb42a9753360a32bae7cfd84`）の別途取得と `python renderer/office_brdf_raw_check.py --raw <path> --bsdf <path>` が必要。スクリプトは固定SHA-256と型制限を使うが、一般の任意pickleは読み込まない。較正済み実写や実照度値に対する検証には、同時刻の天空・器具・窓条件、カメラ・測定位置と測定値が必要である。

`--sun-scale 0` で直射を切り替えられる。表示変換の比較は同じ線形画像から再生成できる。
