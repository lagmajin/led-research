# 実写・照度・天空・形状の検証用データ候補

調査時点では、今回の Task70 オフィスと同一の撮影・計測・天候・照明条件が一式揃い、第三者が元データにアクセスできる候補は確認できていない。異なる室、異なる時刻の照度や他者のシミュレーションを、今回のレンダリングの実測誤差として転用しない。

## 1. BRE-IDMP: 同時測定は最も豊富だが配布制限あり

[原著](https://doi.org/10.1177/136578280103300209)および[著者の説明 p.9・13・23](https://www.radiance-online.org/community/workshops/2003-berkeley/presentations/Mardaljevic/rad_val.pdf) によると、実大の模擬オフィスで同時刻に天空145方向輝度、直達法線照度、室内6点の照度、屋外複数面照度を記録し、754時刻の選別セットと室の Radiance 3D モデルが存在する。別の[学位論文](https://projekter.aau.dk/projekter/files/561509893/Master_Thesis_Mie.pdf#page=29)も照度表・モデル・天空に関係するファイル名を列挙する。

ただし一次説明 p.23 は**研究用途限定**かつ元・加工データを同意なく第三者へ渡さない条件を明示し、過去には著者側が配布したと説明する。現行の一般公開ダウンロード先・第三者への再配布許諾は確認できない。室の実写が存在することは[別論文](https://www.academia.edu/645275/Daylight_simulation_Validation_sky_models_and_daylight_coefficients)で確認できるが、同時刻の校正 HDR とは確認できない。利用するなら正規の提供窓口と許諾・再配布条件を確認したうえで、信頼性除外済み時刻、天空パッチ・太陽・照度点・モデルを同定する必要がある。Lab 518 ではなく別実験室。

## 2. NRC Daylighting Laboratory: 実測室と写真、天空の分布は未測定

[Reinhart/Breton の公開報告](https://download.autodesk.com/us/3dsmaxdesign/b3241.mentalrayvalidation_v3.pdf) p.4–5 は 2.85×2.96×4.5 m の実室、照度センサー（最大15点、校正誤差±5%）、屋外直達・拡散照度/放射、5種類の窓条件、室内の写真を記載する。屋外の同時計測は30秒間隔が中心。天空輝度の角度分布は**測っていない**ので、日射から天空モデルを構築した場合には天空モデル誤差と室内光輸送誤差を分離できない。報告は測定値と SketchUp モデルを今後公開予定とするが、今回の調査で現在利用できる元データのURLとライセンスは確認できなかった。室内写真も同一時刻の校正HDRであるとは確認できない。

## 3. 4TU/TU Delft 材質・HDR: 公開予定だがエンバーゴ

[Characterisation of material optical properties for indoor daylight simulation](https://data.4tu.nl/datasets/d2c9e684-faa5-4e8b-b9ee-c0a2baa5c8d2) は実際の会議室の Konica Minolta CM-26dG 実測反射率と HDR 等を含むと説明する。DataCite メタデータのライセンスは CC BY 4.0。ただし一次配布画面はファイル全体が **2027-02-09 まで embargo** と明記する。取得可能後に天空・照度・幾何・実写が同時刻に揃うかを改めて検査し、現時点では利用可能なデータと扱わない。

## 4. 公開論文 Cauwerts/Piderit: 同時刻値と画像の図、元データ未発見

[CC BY 4.0 の論文](https://www.mdpi.com/2313-433X/4/1/19) は同じ室のHDR室内画像、天空画像、屋外の水平全天・拡散照度を同時に得て、建築図・現場測量と材質の測色からモデルを作った。屋外直達法線照度は水平照度と太陽高度から**計算**した値。材質の粗さ・光沢は仮定で、図表には時刻と屋外照度、室内・天空の擬似カラー図が公開される。

論文ページと検索では、同時刻の元 Radiance/Ecotect 3D モデル、天空HDR、校正室内HDR の取得先は確認できなかった。研究者の Radiance のシミュレーション結果を自分のレンダリング結果と称したり、グラフから値を推定して元画素データとみなしたりしない。

## 5. Mendeley の照度ペア: 実データ取得可能、レンダリング入力不足

[Daylight Model Calibration Illuminance Dataset](https://data.mendeley.com/datasets/sd7trh454k/1) は CC BY 4.0。Excel 1ファイルを配布し、2024-12-23作成のバイト列（13,217 bytes、SHA-256 `e0c05e5870e67547d900f88a72888421672ef83e94232b8c983cd818faa73f34`）の取得を確認した。シートは見出しを除き280行で、列は `Measured Illuminance Values` と `Simulated Illuminance Values` の2列。室の計測照度と**既存シミュレーション**のペアとして公開されるが、取得表には行ごとの時刻・位置、天空、室形状、材質がない。公開写真も未確認。従ってこの数値だけでは任意のレンダラーで同じシーンを再現して測定値との独立比較はできない。取得済みコピーは参照用ローカルファイルで、元データは上記配布ページから入手する。

## 6. 小規模での現実的な検査: CIE 171 4.1

[公開された Radiance の検証資料](https://content.gitbook.com/content/fKJnzF2TwHA3APPbiCpF/blobs/bxotm0zgXgVtLVOBOx7w/CIE171_Testing.pdf) は、実測に基づく照度許容範囲、部屋の寸法、測定点の配置を報告する。ただし画像・同時の天空を備えた校正室ではなく、光源配光などの条件が再現できなければ実測と**厳密一致するモデル**にはならない。公開値の出典と基準を明示し、条件が不足した場合は仮定つきの照度検査として報告する。

## 7. Laval PanDORA: 実写HDR・SfM、照度と天空は条件不足

[Laval PanDORA HDR Dataset](https://lvsn.github.io/pandora/dataset/index.html) は14の実室、195枚のHDRパノラマ、カメラ設定とSfM再構成を公開する。配布条件は公式ページから直接取得し出典を示すこと、再配布禁止。公開説明では同時刻の独立した室内照度、絶対校正済み天空、実寸法・材質・器具の実測配光が同一シーンに揃うことを確認できない。HDRとSfMは有望だが、要求の照度・天空と形状の独立検証データとしては未確認。

[関連する Laval Photometric Indoor HDR](https://lvsn.github.io/beyondthepixel/) は測光校正済みパノラマと一部サンプルを公開し、平面照度の推定にも使う。しかしそれだけで天空の同時計測、室の実測材質とランプ配光が揃うとはいえない。上記 PanDORA と別のデータとして扱う。
