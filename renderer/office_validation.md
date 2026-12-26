# Lab 518 の実写・照度と検証可能性

## 室の実写との比較

[IEA SHC Task 70 公式リファレンスルーム報告 §3、Figure 1・3](https://task15.iea-shc.org/Data/Sites/1/publications/T70.C4.2_ReferenceRooms_20260720.pdf) に、参照モデルの元になった Innsbruck 大学 Living Lab 518 の実写がある。写真には複数の机・モニター、広い窓、椅子や計測器が見え、Task 70 の CAD に基づく室内画像と、窓と家具の種類・配置の**定性的な確認**ができる。

同報告は CAD が写真中に見える南西角のコンクリート柱を、代表的な事務室に一般化するため取り除いていると明記する。写真の撮影時刻、太陽位置、天候、器具調光、窓のブラインド状態、カメラ位置・レンズ・応答・露出の対応組は確認できていない。したがって同じカメラ光路の画像差、明るさ・色度差、照度の測定誤差を算出できない。写真の画質に対する定性的なコメントも、光源やレンダラーの正確さを独立に検証したものではない。

報告 §3.2.3.2 の 500 lx は、3箇所の机上に対する**調光制御の目標値**であり、実測照度ではない。今回の調査では同じ日射・ブラインド・器具設定の時系列と、測定位置・単位が対応する照度の公開測定値を確認できなかった。目標値を測定値として RMSE 等を求めてはならない。日射条件を合わせた比較を行うには、同時刻の外光・ブラインド状態・器具電流、室内照度点および校正済みHDR写真が必要。

## 別環境 Cornell Box の校正画像と注意点

[Cornell University の公開データ](https://bowers.cornell.edu/computer-graphics/data) には、物理 Cornell Box の狭帯域 CCD 写真7波長、カメラのメーカー分光感度、フィルターとレンズの分光透過率、光源分光、別途幾何・反射率の表がある。写真はダーク補正とフラットフィールド補正が施されたものとして説明され、1280×1024、16 bit TIFFとして公開されている。これは Lab 518 とは別の実験環境であり、Lab 518 のピクセルや照度の正解値ではない。ページ内の `box.rgbe` は実写でなく合成画像。

調査において公式リンクの [7枚のTIFF](https://web.archive.org/web/20230512133426id_/https://www.graphics.cornell.edu/online/box/box_tiff.zip) と、[フィルター](https://web.archive.org/web/20230512133548id_/https://www.graphics.cornell.edu/online/measurements/filter-spectra/filters.mat)、[レンズ](https://web.archive.org/web/20230512133548id_/https://www.graphics.cornell.edu/online/measurements/filter-spectra/lens.mat)、[カメラ](https://web.archive.org/web/20170614000426id_/http://www.graphics.cornell.edu/online/measurements/sensors/camera.mat)、[箱の光源](https://web.archive.org/web/20230512133548id_/https://www.graphics.cornell.edu/online/measurements/source-spectra/boxsource.mat) を取得できた。光源分光は相対スケールであり、絶対輝度・照度の校正値とみなせない。

ただし、写真では奥の背の高い箱に鏡像が写っており、一方で公式ページの幾何・反射率表は **diffuse objects** 版と説明する。[鏡面を含む版と公開データの差を述べる学位論文](https://dspacemainprd01.lib.uwaterloo.ca/server/api/core/bitstreams/05352970-8e24-4187-9648-af50b6146066/content#page=61) でも別条件の問題が指摘されている。写真の鏡面の面配置・測定分光反射率・撮影条件を幾何表と対応づけられなかったため、これらを同じ場面として数値誤差を出していない。鏡の位置・材料を実写と整合させた別の Cornell 実験は今後の課題とする。

## 今後の別実験候補: 測定照度のある室

[CIE 171:2006 を使った RADIANCE の公開検証資料](https://content.gitbook.com/content/fKJnzF2TwHA3APPbiCpF/blobs/bxotm0zgXgVtLVOBOx7w/CIE171_Testing.pdf) は、6.78×6.72×3.24 m の別室、4灯、床上0.8 mの49点で得られた照度の測定誤差帯とシミュレーション結果を示す。BRDFが得られず壁などを拡散面と近似したと書かれており、Task70の室や今回の実測 BRDF を使った画像と混同できない。測定条件に一致する配光ファイル・位置・入力値を取得して同条件の別シーンを構築できれば、将来の照度検証候補になる。現時点で今回の画像の RMSE を算出したものではない。

同室の [Zech ほか (2025)](https://publications.ibpsa.org/proceedings/bs/2025/papers/bs2025_1189.pdf) はセンサーを備えた Living Lab の再現を扱うが、Results で当該研究の結果はすべてシミュレーションで実測は行っていないと明記している。論文中で「reality」と呼ぶのも詳細なシミュレーション条件であり、公開された [関連データ](https://figshare.com/s/7eae808efdbbddf513ef) を実測照度として使ってはならない。

[Stanford ISET の別の Cornell Box](https://github.com/ISET/isetcornellbox) は、自作した箱の分光測定、スマートフォンの DNG、シミュレーション用スクリプトを公開している。上記 Cornell University の箱とは別物である。論文は同じ箱の光源と面を分光放射計で測ったと説明する一方、公開 [`cboxSpectra.m`](https://github.com/ISET/isetcornellbox/blob/main/scripts/cboxSpectra.m) には一部の測定時の点灯条件が不明、室内の測定比を反射率とする推定は良くないという著者注記がある。MAT ファイルだけでは面内の測定位置を確認できない。条件を揃えた独立の画像・照度検証候補だが、ここで今回のレンダラーとの数値比較を行ったとは言えない。
