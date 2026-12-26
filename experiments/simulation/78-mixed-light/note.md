# 蛍光灯と卓上灯を同時に使うとき光輸送は加算できるか

分類 A（線形光輸送と分光積分）+ C（経路標本）+ D（非線形表示）+ E（有限標本・照明と材質の仮定）。タグ: 混合照明、分光、空間配光、間接反射、色・表示。

## 問い

同じ室内で蛍光灯と温かい卓上灯を単独・同時に点けたとき、どんな混色と影が出るか。別々に描いた線形画像を足すと同時点灯の独立描画に一致するか。

## 前提

室はTask70の公開CADと測定分光反射率を基礎に、実験77のガラス・CC0ソファー・モニターを使用。さらに[Poly HavenのMetal Office Desk](https://polyhaven.com/a/metal_office_desk)を既存机1台に置き換え、[Modern Coffee Table](https://polyhaven.com/a/modern_coffee_table_01)を追加し、隣接モニター1台を既存のCC0モデルに交換した。机は元の幅・高さに合うよう軸別に調整。家具のbase colorはRGBから分光へ変換した近似で、実測室の材質ではない。元の椅子や他の机は維持する。

照明器具の形状は[Poly HavenのCC0卓上灯](https://polyhaven.com/a/desk_lamp_arm_01)を[MintのGLB](https://mint.gg/free-3d-models/clamp-desk-lamp)から取得し、筐体と別メッシュの発光部を分ける。天井管は[HdMの蛍光灯の相対実測SPD](https://hdm-stuttgart.de/open-film-tools/english/cinelight_spectra/)、卓上灯は[公式CIE標準光A](https://doi.org/10.25039/CIE.DS.8jsxjrsn)（白熱光を代表する計算値）を使う。両者とも今回の器具自身の測定SPDや配光ではない。管側面と卓上灯の発光メッシュはLambert、波長範囲380–730 nm。前者の元表は4 nm、後者は1 nmで、蛍光灯を1 nmへ補間しても元の分光分解能は増えない。

[公式CIE 1931 2°等色関数](https://doi.org/10.25039/CIE.DS.xvudnb9b)で正規化し、遮蔽前に全発光面を積分した仮定光束を卓上灯:天井管=0.5:1とする。実測照度や実製品の定格ではなく、器具内部での遮蔽により部屋に出る比は変わる。窓は理想薄板・屈折率1.52、外景と日光はない。環境・材質・光源形状・カメラは点灯切替時に固定し、消灯した発光面は反射率0で残す。FHD 1920×1080、Mitsuba CUDA spectral path、Gaussian画素フィルターσ0.6、深度24、1024 sppを独立seedで積算。照明2種の入力強度と白点は固定する。

## 証明

固定された線形な放射輸送演算を `T`、蛍光灯と卓上灯の分光放射を `S₁,S₂` とすると、経路の各寄与は光源放射に比例するので、すべての直接・間接経路を含めて期待値 `T(S₁+S₂)=T(S₁)+T(S₂)`。XYZへの積分と線形RGB変換も線形であり、両画像を線形領域で足せる。現実に出力が温度や他方の光源に影響される場合、材料が非線形・時間変化する場合はこの仮定を別途確認する。

色度の正規化や表示圧縮 `g(y)=y/(1+y)` は非線形なので `g(T(S₁+S₂))` と `g(T(S₁))+g(T(S₂))` は一般に異なる。光源ごとに色補正した画像の和も、同じ色・露出設定の線形和とは限らない。独立したモンテカルロ画像は有限標本の差が残るため、1画素の一致は厳密には要求しない。

## 数値検証

`python experiments/simulation/78-mixed-light/check.py` の出力。以下は単一のTask70壁反射率で、入射の各SPDを視感度積分Y=1に規格化した分光積分。warm_ratioは卓上側の入射Yの係数であり、画像の器具光束比と同一ではない。

```text
warm_ratio reflected_Y chromaticity_x chromaticity_y max_xyz_superposition_error
0.00 0.868314946 0.315145993 0.326913707 0.000000000000e+00
0.10 0.955406580 0.325194071 0.332989333 1.110223024625e-15
0.25 1.086044032 0.337748314 0.340580327 1.332267629550e-15
0.50 1.303773118 0.353879933 0.350334401 2.442490654175e-15
1.00 1.739231290 0.375372062 0.363329737 2.664535259100e-15
tone_map_of_sum 0.375000000 sum_of_tone_maps 0.452380952 difference 0.077380952
assert: passed; fluorescent measured; CIE A calculated; wall measured; fixture not matched
```

FHDでは天井8192 spp、卓上16384 sppの独立seedを各々平均して線形和にし、別seedの同時点灯4096 sppと比較した。`python renderer/office_mixed_analysis.py` の出力。ROIは画面 x=1300–1849、y=700–1049 の明るい対象画素（机周辺を含む）で、各群差は有限標本のノイズを含む。

```text
ceiling spp 8192 mean_y 0.004932825691 half_spp_diff_rmse_over_mean_y 0.037242445 roi_mean_y 0.002187486319 roi_half_diff_rmse_over_mean_y 0.045141045
desk spp 16384 mean_y 0.000511054082 half_spp_diff_rmse_over_mean_y 0.267261455 roi_mean_y 0.002372037443 roi_half_diff_rmse_over_mean_y 0.119981503
both spp 4096 mean_y 0.005443466888 half_spp_diff_rmse_over_mean_y 0.069958246 roi_mean_y 0.004557733625 roi_half_diff_rmse_over_mean_y 0.127531976
mixed_half_difference_rmse_over_mean_y 0.042057729 mixed_roi_half_difference_rmse_over_mean_y 0.066012918
linear_sum_vs_direct mean_bias_percent -0.007584387 rmse_over_mean_y 0.040654527 roi_rmse_over_mean_y 0.072216545 roi_y_sum 0.004559523761 roi_y_direct 0.004557733625
```

平均輝度は相対単位。直接描画と合成の平均差は小さいが、画素ごとのRMSEは残るため全画素の一致を示すものではない。`renderer/office_mixed_check.py` は3条件の形状・テクスチャ26ファイルが一致することを確認し、光源の放射設定は別に検査する。

## ノイズ低減の比較

卓上光の独立した8192 spp画像をA・Bとし、Aを半径2画素の輝度ガイド付きバイラテラルで処理してBと比較。空間σ=1画素、log輝度差σ=0.3、ε=1e-6。Bも有限標本であり真値ではない。`python renderer/office_mixed_bilateral.py` の一実行の出力。

```text
all raw_vs_independent 0.267256320 bilateral_vs_independent 0.228732139 mean_change_pct -0.196266174
desk_roi raw_vs_independent 0.119952261 bilateral_vs_independent 0.098861404 mean_change_pct +0.010478497
GPU_bilateral_seconds 0.371569 radius_pixels 2 spatial_sigma 1 log_luminance_sigma .3 epsilon 1e-6
all full_filtered_minus_raw_y_rmse_over_mean 0.007996893 mean_change_pct -0.009232759
desk_roi full_filtered_minus_raw_y_rmse_over_mean 0.021223471 mean_change_pct +0.017142296
full_filter_seconds 0.021852
```

所要時間は同一環境の単発Python計測（転送を含む）で性能保証ではない。卓上光のみに近似をかけ、未処理の天井光と線形合成した表示版も作った。細い模様や微小な光の粒を変える可能性があり、未処理HDRと区別する。

OptiXをalbedo・法線ガイドなしで試した `python renderer/office_mixed_denoise.py` の一実行では、混合光の同じ独立系列比較で全体RMSE 0.042057857→0.041506130、机ROI 0.066008065→0.065992637と改善は小さかった。[Mitsubaの説明](https://mitsuba.readthedocs.io/en/latest/generated/api/mitsuba_films_and_image_blocks.html)も複数画素に広がる再構成フィルターではOptiXがノイズを残す可能性を挙げており、Gaussianを使った今回の結果だけで一般的な性能は判断しない。

## 省略の効果

仮に天井・卓上・同時点灯の3画像を各8192 sppでそれぞれ計算すると、合計24576標本/画素。2光源を各8192 sppで別描画して線形和から3条件を作れば16384標本/画素で、8192（33.333%）減る。今回の実測では卓上灯のノイズが大きいため卓上側を16384 sppに増やし、天井8192 sppと直接比較4096 sppを足して28672標本/画素となり、各8192の3画像より4096（16.667%）多い。標本配分は異なるため同品質の比較ではない。ただし算定は光路標本の数であり、光源選択やノイズ分散が異なるため画質と実時間が同じとは限らない。幾何・材質・光源条件が変われば再描画が必要。

## 限界・次の問い

器具の実測角度配光、絶対照度、材質の分光BRDF、実写や同時刻の天空との照合はない。CIE Aは代表スペクトルで実際の卓上灯の測定値ではない。32分割の管の軸むら、薄板ガラス、RGB材質、窓外が黒という仮定も残る。波長依存配光と同一器具の実測、より強い・弱い卓上灯や色順応、暗部の収束と高速化を調べる。


## 卓上灯をカメラ側へ向けた再描画と実時間

上記の数値は卓上灯が奥向き（`--lamp-facing away`）の結果。カメラから発光部が見えないという指摘を受け、同じ器具を鉛直軸まわりに180°回した `toward` 条件を追加した。`python renderer/office_lamp_visibility.py` では発光メッシュ上10000点を面積抽選し、カメラ方向の投影寄与のうち器具筐体に遮られない割合を算出する。室内の他の物体による遮蔽はこの検査に含まれない。

```text
away visible_projected_fraction 0.000000000 samples 10000
toward visible_projected_fraction 0.348269087 samples 10000
assert: passed; only occlusion by lamp housing, not room objects
```

同じ形状・材質の3点灯状態で天井4096 spp・卓上8192 spp・直接両点灯2048 sppを別seedで再描画。`python renderer/office_mixed_front_analysis.py` の出力。RMSEは独立系列の差で、直接側も有限標本。

```text
ceiling spp 4096 mean_y 0.004927244713 half_rmse_over_mean_y 0.052175172 roi_mean_y 0.002138802957 roi_half_rmse_over_mean_y 0.064145106
desk spp 8192 mean_y 0.004447390442 half_rmse_over_mean_y 0.130895424 roi_mean_y 0.000842134061 roi_half_rmse_over_mean_y 0.232672282
both spp 2048 mean_y 0.009374773766 half_rmse_over_mean_y 0.127764045 roi_mean_y 0.002983264407 roi_half_rmse_over_mean_y 0.149002759
sum_vs_direct mean_bias_percent +0.001478565 rmse_over_mean_y 0.072356679 roi_rmse_over_mean_y 0.084671717
filter all raw_vs_independent_rmse 0.130891008 filtered_vs_independent_rmse 0.129986233 mean_change_percent -0.023848375
filter desk_roi raw_vs_independent_rmse 0.232620688 filtered_vs_independent_rmse 0.209673733 mean_change_percent +0.285679922
filter_first_seconds 0.764386 blend_full_below_y .005 no_filter_above_y .01
```

別の再実行で保護された明るい7564画素について、処理前のfloat32 RGBとの差は最大0だった。実行時間はその都度変わる。

当初、光源も含む全画素にバイラテラルを適用すると、卓上光の全画素独立系列差が0.130891008から0.960651668に悪化した。そこで相対Yが0.005未満では処理し、0.005–0.01で滑らかに減らし、0.01以上では処理しない条件に変更した。閾値はその失敗を見て選んでいるため独立した検証ではなく、真値への誤差や未検証シーンの画質を保証しない。未処理HDRも保存する。

RTX 4070 Tiで各1024 sppの `mi.render` とホスト配列化を `perf_counter` で測った値を `front_timings.csv` に記録し、`check.py` が集計する。1回のシーン作成は各条件で1回、画像の保存・入力取得・表示変換は時間に含まない。単発の実測で、他のGPU・シーンや負荷では変わる。

```text
front_timing ceiling passes 4 total_seconds 84.286689 mean_seconds 21.071672 min_seconds 19.469973 max_seconds 21.845667
front_timing desk passes 8 total_seconds 164.768298 mean_seconds 20.596037 min_seconds 13.479037 max_seconds 27.958933
front_timing both passes 2 total_seconds 37.126907 mean_seconds 18.563453 min_seconds 18.511590 max_seconds 18.615317
front_render_only_total_seconds 286.181894
```

同時点灯そのものの2048 spp画像は2回の合計37.126907秒。今回の切替画像と検証画像を含む14パスの描画部分は286.181894秒で、これは単一画像を描く時間ではない。`--passes` で同一シーンを1度構築して複数seedを描画するが、光源切替ごとに別シーンの構築が必要。
