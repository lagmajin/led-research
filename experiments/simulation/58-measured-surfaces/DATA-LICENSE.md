# 実測分光反射率データの出典

Frederic Rudawski, Sırrı Aydınlı, Kai Broszio, *Spectral reflectance and transmittance of various materials*, Technische Universität Berlin, 2021、version 2。DOI [10.14279/depositonce-11893.2](https://doi.org/10.14279/depositonce-11893.2)。

- ファイル `tu_berlin_reflectance.csv` は公開の `Spectral_reflectance.csv` のファイル名を変更したもの。内容は無変更。SHA-256: `a5feceafc80616e300ccf4c6a07ed22598d0804c07a1230b18f0ec2058777696`。
- [資料ページ](https://depositonce.tu-berlin.de/items/f18ba774-45a6-4c4e-a59a-752c35938e75/full)に [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) と記載。原データと測定解説は同ページから取得できる。
- 原資料 Figure 1 に従い WF7 をサクラ材のワニス仕上げ、S2 を赤レンガ、WC1/WC9 を壁塗料とした。5 nm 間隔の反射率を測定 SPD の不等間隔波長へ線形補間した。面の Lambert 反射は本実験の仮定であり角度分解 BRDF の測定ではない。
- 原 CSV の木材ヘッダに重複ラベルがあるため、解説 PDF の Table 2 の列順 WF1–WF10 と数値を照合し、7 番目を WF7 と特定。WC1 と WC9 はそれぞれ表の 1 番目と 9 番目。
