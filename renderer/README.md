# 分光の室内レンダラー

床・壁・球と発光面が見える室内を、蛍光灯の実測分光と材質の実測反射率で描画する。発光面の寸法、床の光沢とグレアは仮定したモデル。CPU と NumPy を使用する。

## 描画

リポジトリのルートで実行する。

```sh
python renderer/render.py --width 384 --height 288 --samples 256 --bounces 6 --light area --light-length 1.2 --light-width 0.15 --material ggx --gloss 0.04 --roughness 0.4 --glare both
```

`renderer/output/` に線形画像 `room_linear.npy`、グレアのオン・オフ画像と比較画像、切替画面 `viewer.html` を出力する。`--glare on` または `off` なら指定した画像だけを出す。`--output` で出力先、`--seed` で乱数を変更できる。`--bounces` は 0–12、`--gloss` は 0–1 の範囲。`--material ggx` では `--gloss` は中性鏡面の F₀、`--roughness` は 0.05–1 の知覚的粗さで α=roughness²。従来の近似は `--material phong`。`--material ward` は Ward 1992 のワニス塗装合板の実測にフィットした無彩色 BRDF 係数を床に使う（ρd=0.33、ρs=0.025、αx=0.04、αy=0.11）。波長色は別の木材試料の測定値を光源下で Y=0.33 に調整して併用する仮定で、同一試料の分光 BRDF ではない。このモードでは gloss と roughness は使わない。`--light area` は天井にある下向きの一様な Lambert 矩形面で、長さ・幅の単位は m。面の大きさは仮定であり、実在する蛍光管の寸法・配光の実測ではない。

`--light point` を指定すると従来の点光源に戻る。`--profile` のみを指定した場合も互換性のため点光源を選ぶ。配光を指定しなければ全方向に一定。対応する角度配置の EULUMDAT を持っている場合は `--light point --profile path/to/fixture.ldt` とする。現在対応するのは 4 象限対称、C 方向 100 点・3.6° 刻み、γ 方向 0–114°・1° 刻み、照明器具 1 個の特定形式だけ。非対応ファイルは拒否する。表の範囲外の γ>114° は 0 と仮定し、強度は最大で正規化する。`--light area --profile path/to/fixture.ldt` では面上の輝度を一様と仮定し、遠方配光から方向別の輝度を再構成する。85°を超える方向は発散を避けるため余弦の分母を固定し、下向き半球の総光束を既存の相対値 4π に規格化する。これは近接場や器具の実際の輝度分布の測定ではなく、上向き配光も再現しない。入力の権利と測定条件は利用者が確認する。器具と SPD が別データなら組み合わせは仮想であり、絶対光束や実在する器具を再現したものではない。

## 散乱だけを切り替える

保存した線形画像から再描画せずに表示を作る。

```sh
python renderer/view.py --input renderer/output/room_linear.npy --glare both --amount 0.18
```

`--glare on` / `off` / `both`、`--amount 0..1`、`--exposure`、`--output` を指定できる。`both` では `viewer.html` のボタンで画像を切り替えられる。グレアは仮定した 2 個の正規化ガウスで線形光の一部を再分配する表示であり、眼の実測 PSF や実際の順応ではない。幅は画像ピクセル単位のため、解像度を変えると視角に対する幅が変化する。黒い画面外からの光は含まない。矩形面の見える部分は発光して描かれ、点光源は画像に直接描かれない。

## 物理と限界

- 壁・床には [TU Berlin の反射率](../experiments/simulation/58-measured-surfaces/DATA-LICENSE.md)、色変換には [CIE 1931 2° 表](../experiments/simulation/57-cie-multibounce/CIE-DATA-LICENSE.md)、光源には[蛍光灯 SPD](../experiments/fluorescent/52-measured-temperature-spd/DATA-LICENSE.md)を使用。波長刻みは光源の約 0.42–0.48 nm の不等間隔。
- 球は床に接しており、WC9 と同じ仮想拡散材。床は単一散乱の GGX、Smith の遮蔽、入射・出射にそれぞれ作用する Schlick Fresnel と測定した分光反射率を組み合わせる近似。床の測定値は拡散単体の反射率でも角度分解 BRDF でもなく、光沢 F₀ と粗さは仮定である。一部の視線角では半球積分を検査済みだが、全パラメータでのエネルギー保存と実測への一致は未検証。
- 前壁はカメラには表示せず、光輸送では存在する。面光源は一様な下向き Lambert 放射で器具の構造を省略。等方点光源と同じ相対総放射量に規格化し、面積が変われば輝度も変わる。直接照明を面でサンプルし、次の経路が発光面へ当たった場合は二重加算しない。有限の間接反射・標本数、sRGB 外のクリップ、画面外の光を省く誤差がある。
- サブエージェントが行った独立した [CIE 視覚モデルの研究](../experiments/vision/60-ocular-glare/note.md)は等価光幕輝度を扱う。描画画像には絶対輝度と視角の校正がないため、現時点では表示用フィルタをそのモデルと同一視しない。

`python renderer/check.py` で散乱率 0 の恒等、`python renderer/check_area.py` で光源の積分と部分遮蔽、`python renderer/check_material.py` で GGX の相反性と混合標本の一致を確認する。

追加検証: `python renderer/check_photometry.py`、`python renderer/check_ward.py`。Ward の原著: [Measuring and Modeling Anisotropic Reflection](https://home.cis.rit.edu/~cnspci/references/ward1992.pdf)。

## 実測配光と同一試料の分光 BRDF

`python renderer/fetch_artcolor.py` でメーカー公開の IES を `renderer/local-data/` に保存する。再配布条件が不明なため IES は同梱しない。ハッシュが変わった場合は取得を中止する。続いて次を実行。

```sh
python renderer/render_measured.py --width 256 --height 192 --samples 256 --bounces 6 --light area --light-length 1.0 --light-width 0.12 --profile renderer/local-data/artcolor.ies --output renderer/output-spectral-measured
```

床と左壁には同一の薄青色仕上げ材の波長・方向別実測 BRDF を使い、光路ごとに波長を1つ抽選する。直接光のみの `direct_only.png` と線形データも保存する。[実験ノート](../experiments/simulation/64-measured-spectral-brdf/note.md)に測定・補間・検証条件を記す。IES はメーカーが測定を説明する LED テープだが、独立試験所は未確認。光源 SPD は別の蛍光管で、LED の色や絶対光束は一致しない。BRDF はワニスではなく、測定外の角度は最近傍値の延長であり、再現誤差や色を保証できない。

`--profile` に対応する IES を使う際は、Type C・TILT=NONE・鉛直0–180°・水平0–360°の全格子か水平0–90°の四分対称表を受け付ける。その他の対称表や形式は未対応。`python renderer/check_measured.py` は合成 IES と波長抽選、実測 BRDF の最近傍誤差を検査し、ローカルの IES があれば配光積分も検査する。

## 同じ LED 試験の SPD と配光、BRDF 補間

次のコマンドはメーカー公開の同一試験番号に対応する IES と SPDX を取得し、ハッシュを検証してローカルに置く。ファイルの再配布条件が確認できていないためリポジトリには同梱しない。

```sh
python renderer/fetch_acuvivid.py
python renderer/check_acuvivid.py
python renderer/render_measured.py --width 192 --height 144 --samples 256 --bounces 24 --save-depths --light area --light-length 0.29845 --light-width 0.0127 --profile renderer/local-data/acuvivid.ies --spd-file renderer/local-data/acuvivid.csv --output renderer/output-acuvivid-final
python renderer/check_interpolation.py
python renderer/check_convergence.py --run
```

`--spd-file` はヘッダーなしの波長 nm、値の2列 CSV。SPD と IES は同じ型番・試験番号に対応するが、測光と分光は別装置で測定した。画像は光束を 4π に相対正規化し、同一形状の面配光を全波長に仮定する。実測面の輝度分布と絶対輝度は再現していない。BRDF は12点の逆距離重みを格子に保存し、三線形補間で滑らかにつなぐ。`--brdf-interpolation nearest` で旧近傍法を選べる。検証・角度外挿・24反射以降の限界は[実験65](../experiments/simulation/65-same-led-interpolation/note.md)を参照。

## GPU フル HD と48回の比較

CUDA 対応 NVIDIA GPU と CuPy が必要。あらかじめ `python renderer/fetch_acuvivid.py` で同一 LED の IES と SPD を取得する。

```sh
python renderer/render_gpu.py --width 1920 --height 1080 --samples 2048 --bounces 48 --roulette-start 12 --roulette-prob 0.8 --output renderer/output-acuvivid-fhd-2048
python renderer/fetch_starr.py
python renderer/check_extrapolation.py
python renderer/check_convergence_deep.py --run
python renderer/check_gpu.py
```

GPU 版はこの AcuVivid IES・同じ矩形寸法・実測 BRDF 室内に限定。波長は層化抽選、画素内位置は乱数、深い反射は継続確率で補正する。線形 XYZ/RGB と、グレアのオン・オフ画像を保存。CPU の48回・GPU 版の照合、疑似外挿と実測別材質の反例、反射回数・ノイズの比較は[実験66](../experiments/simulation/66-wide-angle-fhd/note.md)を参照。グレアは従来通り仮定した表示フィルタで、眼の実測モデルではない。光源の絶対輝度や BRDF の真の未測定角度は未校正。

## 96回までの収束と材料データの確認

同一試料について、出射約72°の独立実測は未確認。入射側の測定を相反性で交換する条件付き検査と、分光表から計算した AM1.5G 域内平均を公開広帯域表と比較した結果には、原因未確認の差がある。画像は公開分光表を入力にした試算であり、材質の実物との一致は確立していない。[実験67](../experiments/simulation/67-same-sample-fhd96/note.md)を参照。

```sh
python renderer/fetch_isfh_comparison.py
python renderer/check_reciprocity_wide.py
python renderer/check_spectral_consistency.py
python renderer/check_convergence_96.py --run
python renderer/render_gpu.py --width 1920 --height 1080 --samples 4096 --bounces 96 --seed 650 --roulette-start 12 --output renderer/output-fhd96-4096-seed650
python renderer/render_gpu.py --width 1920 --height 1080 --samples 256 --bounces 96 --seed 670 --roulette-start 48 --roulette-prob 0.95 --tail-after 48 --save-tail --output renderer/output-fhd-tail96-seed670
python renderer/check_gpu_tail.py --run
```

`--save-tail` は指定深さの後の XYZ 寄与を別保存する。小さい差を float32 の総画像同士の引き算で求めると丸めが支配的な場合がある。画素ごと・標本数の検証を再現するには実験ノートに記した複数 seed が必要。

## 160回・FHD と露出比較

最大160回まで指定できる。`--tail-after 96 --save-tail` は97回目以降のみを別の `tail_xyz.npy` に保存し、小さな寄与が総画像の float32 引き算で消える問題を避ける。

```sh
python renderer/render_gpu.py --width 1920 --height 1080 --samples 8192 --bounces 160 --seed 650 --roulette-start 12 --output renderer/output-fhd160-8192-seed650
python renderer/view.py --input renderer/output-fhd160-8192-seed650/room_linear.npy --exposure 4 --glare both --output renderer/output-fhd160-8192-exp4
python renderer/fetch_isfh_comparison.py
python renderer/fetch_isfh_history.py
python renderer/check_broadband_hypotheses.py
python renderer/check_all_materials_consistency.py
python renderer/check_isfh_history.py
python renderer/check_convergence_160.py --run
```

線形画像は共通で、露出だけを変えれば光路を再計算せずにハイライトを確認できる。現行の分光・広帯域表には条件付きで整合しない行があり、公式の波長範囲・版や処理は未確認。元表が誤りと断定せず、材質の実物一致も保証しない。反射と画素の有限標本比較、測定条件は[実験68](../experiments/simulation/68-material-cause-fhd160/note.md)に記載する。

## 材料表の検証と表示上の白飛び

実験68では、全域 AM1.5G と域外反射が非負という条件の下で、同じ試料の分光表の寄与が広帯域表を超える行を確認した。公開履歴では分光ファイルだけが改版されているが、旧ファイルの実体と公式の積分範囲は未確認。結果は条件付きであり、元データの誤りと断定しない。

```sh
python renderer/fetch_isfh_comparison.py
python renderer/fetch_isfh_history.py
python renderer/check_broadband_hypotheses.py
python renderer/check_all_materials_consistency.py
python renderer/check_isfh_history.py
python renderer/render_gpu.py --width 1920 --height 1080 --samples 8192 --bounces 160 --seed 650 --roulette-start 12 --output renderer/output-fhd160-8192-seed650
python renderer/exposure_compare.py --input renderer/output-fhd160-8192-seed650/room_linear.npy --output renderer/output-fhd160-exposure
python renderer/check_display_clipping.py
```

露出比較の viewer は、同一の線形 RGB から露出4と8の画像を作る。これは光路を再計算せず、物理光量・材質の校正にもならない。実測表の条件付き診断とFHDの画素・標本収束は[実験68](../experiments/simulation/68-material-cause-fhd160/note.md)。

## 実測オフィスを GPU 分光描画

[IEA SHC Task 70 Reference Office (Lab 518)](https://zenodo.org/records/20344638) の CAD、同室で測定した11種の分光反射率、器具形状と代表的な 840 蛍光灯スペクトルを使用する（CC BY 4.0）。反射率は380–730 nm、光源は380–780 nm・5 nm刻み。描画は両者の共通範囲380–730 nmとし、反射率を補間する。材質は Lambert 拡散、器具も Lambert 面光源、窓・昼光は省略。付属 LDT 配光は未適用である。出力は絶対照度や実写との校正を行っていない。

```sh
python -m pip install numpy mitsuba rhino3dm
python renderer/office_fetch.py
python renderer/office_render.py --width 1920 --height 1080 --spp 2048 --depth 24 --seed 42 --output renderer/output-task70-office
python renderer/view_display.py --input renderer/output-task70-office/room_linear.npy --output renderer/output-task70-office/display --exposure 20
python renderer/check_office.py
python renderer/check_display_transform.py
```

Mitsuba 3 の CUDA 分光パストレーサーを使用し、既存 CuPy カーネルとは別の描画経路。`view_display.py` の viewer からクリップ／明部圧縮と仮のグレアを切り替えられる。既存のデータが異なる場合、取得スクリプトは上書きを拒否する。別試料の測定分光 BRDF の焼き込みは `python renderer/rgl_bake.py`、詳細は [rgl_data.md](rgl_data.md)。これはこのオフィスの材質に使ったことを意味しない。

詳細な出典・制約と4パスの再現手順は [office_README.md](office_README.md)。

## 測定配光・光沢と窓からの昼光

[Task 70 参照データ](https://doi.org/10.5281/zenodo.20344638)（CC BY 4.0）の照明器具形状・LDT 測光配光、同室11材質の測定分光反射率と窓形状を使用。配光は C0/C90 の表を各方向へ補間して面光源へ適用する。C0の設置方位、発光面の位置別輝度、波長別配光は仮定で、絶対光束は未校正。角度ごとの検証と制限は [office_light.md](office_light.md)。

机と床の光沢は roughplastic（粗さ0.15、拡散成分には測定反射率の0.9倍）という仮定で、同一試料の BRDF 実測ではない。窓は均一なD65天空×Task70窓の OPTICS 計算透過率を発する面とし、窓ガラスの反射・方向依存、外景、直射日光は省略。天空と器具の相対強度0.04も仮定。詳細は [office_window_README.md](office_window_README.md) と [実験70](../experiments/simulation/70-photometry-daylight/note.md)。

```powershell
python renderer/office_fetch.py
# すでに取得したアーカイブを使う場合:
# python renderer/office_fetch.py --archive C:/path/to/Models.zip
python renderer/office_light_check.py
python renderer/office_window_check.py
foreach ($seed in 100..115) {
  python renderer/office_realistic.py --width 1920 --height 1080 --spp 2048 --depth 24 --seed $seed --output "renderer/output-office-v2-seed$seed"
}
$passes = foreach ($seed in 100..115) { "renderer/output-office-v2-seed$seed/room_linear.npy" }
python renderer/office_converge.py @passes --output renderer/output-office-v2-32768 --exposure 35
python renderer/view_display.py --input renderer/output-office-v2-32768/room_linear.npy --output renderer/output-office-v2-32768/display35 --exposure 35
python experiments/simulation/70-photometry-daylight/check.py
```

16パスを線形で合成し、独立な半分ずつの差を確認する。`--no-gloss` は机・床を拡散面に切り替え、`--daylight-scale` は仮の昼光の強度を指定する。Mitsubaがカスタム光源のためエミッターツリーを無効化したという警告を出す場合がある。一般の光源標本化は動作するが、性能上の影響は未測定。

## 方向別窓透過・直射・実測BRDF

Task 70 窓の可視方向透過を分光透過と分離可能と仮定し、D65天空と仮の太陽方向を使用。壁には RGL 別試料の測定BRDFを置く。絶対照度や実写と同一の条件は得られていない。実測BRDFの法線方向評価には再現性の未解決点がある。実行手順・出典・近似は [office_v3_README.md](office_v3_README.md)、実写との比較条件は [office_validation.md](office_validation.md)、角度表とGPU検査は [office_directional_window_README.md](office_directional_window_README.md)。

## 実測照度比較とBRDF初期化の修正

実測に基づく別の照度試験室の測定帯との近似比較、RGL 測定点での直接光レンダリング、Mitsuba 3.10 の BRDF プラグインの隔離修正と再描画は [office_validation72.md](office_validation72.md)。実写・天空・照度が同じ条件で揃う再現用データは未確認。

## 実測配光の49点照度

CIE 171 4.1の4灯のEULUMDATと公式測定帯を使用して49点を評価する。元LDT・検証用ワークブックはライセンス不明のため同梱せず、取得元を固定する。再現と近似条件は [office_cie171_49_README.md](office_cie171_49_README.md)、法線BRDFの遮蔽域は [office_brdf_residual_README.md](office_brdf_residual_README.md)。

## 円筒管の蛍光灯とネオン

仮定のランバート円筒によるFHD比較と独立標本の検証は [office_tube_README.md](office_tube_README.md)。同一管の角度配光は未取得。

## 管端・発光むらとHDR

端部と発光むらを仮定した分光描画、線形EXRとSDR表示比較は [office_tube_ends_README.md](office_tube_ends_README.md)。実測の軸方向分布とは区別する。

## 管の輪郭とCC0ソファー

モニター座標・UVとソファーを調整し、ガウシアンの画素フィルターで比較する。再現手順と限界は [office_quality_README.md](office_quality_README.md)。

## 蛍光灯と卓上灯の複合照明

光源別HDR、線形合成、独立同時描画、ノイズ比較とCC0家具の導入は [office_mixed_README.md](office_mixed_README.md)。

## CPUキャッシュと標本化

複合照明のCPU準備とGPUノイズ、CC0椅子は [office_optimized79_README.md](office_optimized79_README.md) を参照。

## 発光体別デバッグパス

拡散反射と残りの分離、光源単位の選択は [office_debug_README.md](office_debug_README.md)。

## 拡散デバッグの高速化とPBR材質

[office_pbr81_README.md](office_pbr81_README.md) を参照。
