# 92 実測と計算を照合する前に確認する条件

[Clotilde Pierson, 2022, Validation of Spectral Light Simulation Tools: Dataset of Simulated and Measured Indoor Light Exposure](https://doi.org/10.5281/zenodo.5919054) の [README](https://zenodo.org/records/5919054/files/README.docx?download=1)、[実験手順書](https://zenodo.org/records/5919054/files/ExperimentalProtocol.docx?download=1)、[査読論文 §§2.1–2.3・図4](https://pure.tue.nl/ws/portalfiles/portal/287261091/Validation_of_spectral_simulation_tools_in_the_context_of_ipRGC_influenced_light_responses_of_building_occupants.pdf#page=6)を照合した。[前回の配布索引調査](91-nearfield.md)では不明だった校正と測点の条件を整理する。

## 電灯条件の識別

電灯は EL、オランダの Eindhoven は NL。遮光した室内で、各条件とも同種の器具を2台使用。FL は蛍光灯 3030 K、LEDWARM と LEDCOOL は調色 LED の 2795 K と 6436 K。机1は間接光、机2は直接光主体、机3は両者の混合。視線の正面を向く床上1.2 mの鉛直面で評価する。水平な机上面の照度とは異なる。点灯後1時間以上待ち、約1時間を6分間隔で記録した。論文の99件は3照明条件×3席×11回で、独立した99種類の配置ではない。

## 何を比較できるか

- Hagner SD2 の鉛直照度は Measurements/Illuminance の処理済みCSVで、向き・席・照明条件・時間を合わせる。隣の分光計で得た Measurements/SpectralIrradiance の処理済み値には照度計に基づく校正が入る。分光積分と照度計が一致しても、独立な二つの計器での予測検証には数えない。
- README の Measurements/ImagesFOV 欄は、HDRカメラが未校正で、スポット輝度計による参照測定もないと明記している。撮像値は絶対輝度 cd/m² の基準にはできない。180°画像は機器・投影・位置を合わせ、相対的な分布や輪郭を比較する。JPGや掲載図には表示変換も入るため、露出を正規化しても絶対測光の誤差には換算しない。
- 実験手順書の図3bと査読論文の図4bには電灯条件の机2の現地画像と基本 Radiance の計算画像がある。これらは著者が作成した比較用の図。照明条件や時刻を示す識別子がなければ特定CSVの行に対応すると仮定しない。今回のバーや別の描画エンジンの精度を示す画像でもない。
- 配布資料に記載されたシミュレーション出力は各席の放射照度データ。Radiance は3、Lark は9、ALFA は81チャンネル。生のRGB値と波長帯平均の分光量を同じ式で測光値に変換できない。波長帯平均値の場合は波長幅を一度だけ積算し、処理済みの列定義とスケールを先に確認する。
- 室内形状の 3dm は Lark が m、ALFA が cm。電灯モデルは3条件を含むので同時に点灯しない。配光はメーカーのIES。位置別に測った同一個体の近接レイとは確認できない。

## 版と係数

ALFA の光損失係数は蛍光灯0.8、LED 1.1とも後処理。Lark は蛍光灯を計算時、LEDを後処理で調整したと報告されている。生値と処理済み値を照合し、既に適用された係数を重ねて掛けない。実験手順書では ALFA の代表SPDを選んだと説明する一方、後発の査読論文では実測SPDをライブラリへ加えたと述べている。配布ファイルへの適用は版ごとに確認する必要がある。

## 出典と再利用

[Zenodo登録情報](https://zenodo.org/api/records/5919054)は公開、[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。README はデータの所有者を EPFL の LIPID 研究室としている。再掲・変換する場合は著者名、データセット名、DOI、ライセンス、変更内容を明記する。査読論文も [Pierson, Aarts & Andersen, 2023](https://doi.org/10.1080/19401493.2022.2125582) の CC BY 4.0。[CIE会議版](https://doi.org/10.25039/x48.2021.OP05) は別の権利表示であり、このデータセットの許諾をそのまま当てはめない。
