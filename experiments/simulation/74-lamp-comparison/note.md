# 実測由来スペクトルで蛍光灯とネオンを同じ室に当てる

分類: A（分光積分と倍率）+ C（経路標本）+ D（色域外のRGB切り捨て）+ E（別器具配光・有限標本）。タグ: ガス放電、蛍光体変換、分光→XYZ、配光、間接反射、視覚・表示。

## 問い

蛍光灯とネオンの公開スペクトルを同じ光学条件・室内材に与えると、直接光と多重反射の色はどう異なるか。同一管の実測スペクトルと配光が揃うか。

## 前提

[Stuttgart HdM](https://hdm-stuttgart.de/open-film-tools/english/cinelight_spectra/)のKino Flo 4 feet 4 bank KF55、PR650測定・白板反射率補正済み相対分光を使用。380–780 nm、4 nm間隔の101点。試料・測定幾何は元資料参照。ネオンは[Getty Conservation InstituteのAppendix 4](https://www.getty.edu/publications/neon/resources/)のNeon Reference、360–830 nmの1 nm刻み。ページは実測管の分光を説明するが、この表の個体・電流・器械関数と図の測定との同一性は未確認。1 nm間隔は1 nmの測定分解能を意味しない。絶対放射束も不明で、両者とも実際の輝線形状が復元されているとは限らない。参照表の権利は個別に明示されていないため原表を同梱しない。Getty本文は非商用条件で公開され、原表にその条件が適用されるかも確認していない。

Task 70のCAD・11材の実測分光反射率、別の蛍光灯器具の実測LDT配光を使用。光源形状は同じ天井面で、同一ネオン管やKino Flo個体の配光ではない。波長と方向は分離可能、面上で一様、窓は測定天空なしで強度1e-10の代用。光沢は机・床の仮定、他は拡散。スペクトルは380–730 nmを1 nm格子へ線形補間しCIE 1931 2°公式表の ȳ で正規化。1 nm化は元情報を増やさない。両ランプで同じ視感度重み付き積分を仮定しているため、絶対光束・同一電力の比較ではない。Mitsuba CUDA spectral path、フルHD、max_depth 24、1024 spp×8独立seed。direct相当はmax_depth 2、1024 spp×1 seed。比較の画像域には窓、暗部と光源を含む。

## 証明

XYZ=∫S(λ)CMF(λ)dλ は S に線形で、Sを正の定数で乗じるとXYZ全体が同倍率になり、色度 xy は変わらない。従って視感度積分を一致させても同じ分光や物体色にはならない。各非負の光路寄与の期待値を足すパストレーサーでは、直接項に間接項を足すと線形輝度は増える。有限標本の2画像の差には乱数誤差が残る。線形sRGB変換後の負値を0にする演算は非線形なので、一般に元のXYZを保存しない。

## 数値検証

`python renderer/lamp_spectra_fetch.py` の後、`python experiments/simulation/74-lamp-comparison/check.py` の出力。両スペクトルは測定解像度や試料が異なる。

```text
fluorescent x 0.311881942 y 0.323385102 integral_Y 43.427081966 peak_nm 436
neon x 0.669088276 y 0.324560111 integral_Y 10.446998723 peak_nm 641
neon_4nm_sample_xy_difference 0.000212776
source_xyz_linearity_and_normalization: passed
```

積分Yは正規化前の相対値であり実光量ではない。ネオン4 nmは公開表の1 nm値を間引いたときの比較で、真の輝線分解能の検証ではない。

`python renderer/office_lamp_analysis.py` の出力。fullY/directYは全画像平均の任意単位、indirect_ratioは(24深度平均−2深度画像)/24深度平均。差には別seedと深度打切りの誤差を含む。4 seedずつの画像のY差RMSEを対象平均Yで割り、画素ごとのノイズ指標とした。

```text
fluorescent fullY 0.001404303751 directY 0.000681500499 indirect_ratio 0.514705776 xy_full 0.354628276 0.361315319 xy_direct 0.338411221 0.347870206 seed_difference_rmse_over_meanY 0.051962745 negative_rgb_fraction 0.000000482
neon fullY 0.001629405750 directY 0.000753411176 indirect_ratio 0.537615983 xy_full 0.672174520 0.323921051 xy_direct 0.671033833 0.324296864 seed_difference_rmse_over_meanY 0.058034774 negative_rgb_fraction 0.797884838
```

差画像は多重反射を含むが、2つの深度は別乱数なので全画素で単調増加するわけではない。ネオン画像の線形sRGBには負成分が多く、表示では0に切っており、物理的な分光色と完全一致しない。

## 省略の効果

1024 sppを8枚平均すると8192 spp相当で、4枚平均2組の差RMSEは蛍光灯で平均Yの5.196%、ネオンで5.803%。1枚だけなら7回の描画・画像保存を省ける一方、独立群比較とノイズ低減を失う。計算量は標本数の比較で速度比の実測ではない。深度2は複数回反射を省くが今回の画面平均Yの約51–54%を失うため、画質上の近似としては大きい。

## 限界・次の問い

両種で同一試料のSPD・角度配光は未発見。特にネオンは管形状も未再現で、今回の画像は色と反射の比較用である。実写・絶対照度の校正、波長別配光、時間変調、同室材のBRDF実測は未実施。極端な色の色域外処理と、4 seed群差が残る暗部はさらに調べる。実スペクトル測定の分解能・装置関数とネオン同一管の角度測光を探す。
