# 実測室の分光レンダリング

Geisler-Moroder ほか、[Reference Models for Spectral Lighting and Daylight Simulations, v2](https://doi.org/10.5281/zenodo.20344638)（CC BY 4.0、[ライセンス](https://creativecommons.org/licenses/by/4.0/)）から、Office の CAD、同室で測った 11 種の分光反射率、代表的な蛍光灯 840 の相対分光分布を使用した。著者の[データ論文](https://doi.org/10.1016/j.dib.2026.112922)と元データ内 README を参照。CAD メッシュを三角形に変換し、ガラス・室外を省略し、反射率から完全拡散材質を仮定する変更を加えた。画像はその派生物。

各反射率は 380–730 nm、10 nm 間隔で、ランプは 380–780 nm、5 nm 間隔。共通の 380–730 nm のみ計算する。5 nm グリッドで前者は線形補間、後者は値をそのまま使用する。730 nm 超のランプ放射は省略される。分光での混合と、間接反射・面光源からの遮蔽を Mitsuba `cuda_ad_spectral` パストレーサーで計算する。画像は線形 sRGB として保存する。カメラは CAD に指定された実測視点ではなく、室内の見やすい位置に設定した。

次の違いがあるため、実室の正確な見えや照度を再現した画像ではない。

- ランプは一般的な 840 型のスペクトルであり、設置された器具の同一ランプを実測したスペクトルではない。絶対放射束に校正していない。
- CAD 上の4つの器具形状を用いるが、公開 LDT 配光を適用していない。形状は均一な Lambert 面光源とした。LDT では45度の法線方向比は C0面0.3155、C90面0.5581、Lambertは0.7071であり、照明分布の差は無視できない。
- 材質は実測「分光反射率」であり、実測 BRDF ではない。角度依存は未測定として全反射を Lambert と仮定した。
- 透明ガラス・窓の BSDF、外光、室外形状、机上の小物は省略している。窓は黒い開口として見える。相対値しかなく絶対照度・色の対実測画像比較は未実施。

## 実行

Python、NumPy、`mitsuba==3.10.0`、`rhino3dm==9.2.0`、CUDA 対応 GPU が必要。

```powershell
python -m pip install numpy mitsuba==3.10.0 rhino3dm==9.2.0
python renderer/office_fetch.py
python renderer/office_render.py --width 1920 --height 1080 --spp 2048 --depth 24 --seed 42 --output renderer/output-task70-office
python renderer/office_render.py --width 1920 --height 1080 --spp 2048 --depth 24 --seed 43 --output renderer/output-task70-office-seed43
python renderer/office_render.py --width 1920 --height 1080 --spp 2048 --depth 24 --seed 44 --output renderer/output-task70-office-seed44
python renderer/office_render.py --width 1920 --height 1080 --spp 2048 --depth 24 --seed 45 --output renderer/output-task70-office-seed45
python renderer/office_average.py
python renderer/check_office.py
```

取得スクリプトは Zenodo `Models.zip` の SHA-256 `b24f2785707e875784e7bc5b9d7b3dcf03e75e006383d7096a68687e30e67f0f` を検証し、必要なファイルのみ抽出、既存の異なるファイルは上書きしない。ランプの公開分光データには 545 nm の鋭いピークがあるため 10 nm に間引かず、元の 5 nm 間隔を保つ。

実行例は RTX 4070 Ti、Mitsuba 3.10.0、1920×1080、2048 spp × 4、最大深度24。各パスは scene 構築を含み 10.991 / 11.145 / 10.185 / 10.072 秒、合計42.392秒。8192 spp の一括実行は GPU メモリ不足となったため独立 seed の線形画像を平均した。物理的な真値を得た証明ではない。独立 4096 spp 二群の線形輝度差は、両群平均輝度 > 0.0001 の画素で RMSE 0.000421914、対象画素の平均輝度比 8.02377%。これには可視境界のサブピクセル差も含む。面・部屋の三角形は計2162個。
