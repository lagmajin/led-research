# 同一器具の近接配光と、独立した照度・画像の検証資料

[前回の調査](87-nearfield-data.md)に続き、器具を測った事例と、第三者が同じ計算を再現できる配布資料を区別した。今回確認した資料の中には、同一個体の位置・方向別発光、試験配置、独立した照度計の読み、同条件で校正された被照面の実写を一括取得できるものはなかった。

## 近接配光と照度計を比較した事例

[Jacobs ほか、LEUKOS 9 (2013)、著者所属大学の記録](https://researchportal.vub.be/en/publications/quality-assessment-of-virtual-prototypes-of-surgical-luminaires-u/) は手術灯の位置・角度別レイを用い、試験配置を再現して実測照度と比較した。[著者の図と本文](https://www.researchgate.net/figure/Illustration-of-the-physical-setup-used-to-evaluate-the-optical-performance-of-surgical_fig3_236676709)では器具の下方 1 m の測定面、遮蔽時と非遮蔽時の中心照度などを確認できる。遮蔽物を入れると、同じ遠方光度でも光が発光面のどこから来たかの違いが現れ得る。遮蔽を変えた試験は実装の検証候補になる。元のレイファイルや校正済みの被照面画像の公開は確認できず、この研究の照度を別の照明の検証値には使えない。

## 近接配光と器具そのものの輝度画像

[Audenaert ほか、Optics Express (2013)、公開本文 §3](https://lirias.kuleuven.be/retrieve/78b33903-f92b-4df4-83ee-01c814abd512) は直径 23 mm のリモート蛍光体 LED モジュールを 0.5° 刻みで測定した。図3、5、6は極角 0°、30°、60°、80° について、フィルムの有無を分けて実測輝度画像と再構成画像を比較している。これは器具を直接見た画像であり、照らされた部屋の写真ではない。近接測定と同じ装置に由来するので、独立した照度基準とも区別する。TTR 原本の取得先は未確認。

[TU Wien の Nearfield Viewer](https://www.cg.tuwien.ac.at/research/publications/2025/KOEPPEL-2025-Nearfield/) は [報告書の図1](https://www.cg.tuwien.ac.at/research/publications/2025/KOEPPEL-2025-Nearfield/KOEPPEL-2025-Nearfield-report.pdf) に Ambitus 器具の撮影方向ごとの画像例がある。公開欄は画像と報告書で、全方向の生データと照度計の組は確認できない。

## 配光ファイルを採用する前の注意

[IES による LM-91 の解説](https://ies.org/fires/the-use-of-near-field-data-for-accurate-modeling-of-horticultural-and-germicidal-applications/) にある距離別の配光は、指定した面の測定値を点光源の等価光度に変換する方式。発光面の位置と方向を保持するレイとは異なる。元の照度面と一致しても独立検証にはならず、別の距離や途中に遮蔽物のある構図にそのまま流用しない。

[検査用照明の近接照度実験 (2026)](https://www.mdpi.com/2076-3417/16/15/7454) も実測照度の一部を掲載するが、Data Availability Statement で完全なデータは非公開と明記されている。入力は IES の離散光源近似であり、測定済みの位置・方向別レイではない。
