# 実測パネルの照度と複合照明の収束

## 同じパネルの測定値との比較

[Mokran et al., LEUKOS 22(4), 2026, DOI 10.1080/15502724.2025.2577328](https://doi.org/10.1080/15502724.2025.2577328) の表5–7。実器具のLEDパネルの発光部は0.55×0.55 m、測定光束4925 lm。光軸から0、0.5、1 mずらした各位置で高さ1、1.5、2、3、4、5、6、7 m、合計24点の照度を測定。黒い室（壁反射率5%未満）、24.9±1°C、相対湿度42±5%、安定した電源。公開論文はCC BY 4.0。測定機の不確かさ・表の丸め・残留反射を含む。

角度配光図は存在するが生のIES/LDT数表・面内の輝度・同条件の室内校正実写は未取得。そこで一様Lambert面を仮定し、法線方向1689.4 cdは論文の点近似の1 m値1689.4 lxを逆算した値を使用。これは同論文の測光モデル由来で、24の実測照度そのものへのフィッティングではない。全光束4925 lmから理想的Lambert面を仮定すると法線強度1567.676 cdで、法線正規化と同時に一致させられない。誤差に配光近似・正規化の相違が含まれる。

Mitsuba CUDA monoで面積方向サンプル262144/点、24点。遮蔽・室反射なし、角度特性は仮定。独立1024×1024中点積分との差は最大0.471812 lx、最大標準誤差0.487423 lx。

| モデル | 24点RMSE | 24点MAPE | 直下1 m |
|---|---:|---:|---:|
| 有限面、法線正規化 | 27.236358 lx | 3.786197% | 1535.505402 lx |
| 点、法線正規化 | 57.597687 lx | 5.243273% | 1689.400000 lx |
| 有限面、光束正規化 | 20.453677 lx | 4.966841% | 別途CSV |
| 実測 | — | — | 1447.2 lx |

光束正規化面は上記GPU面結果を4925/(π×1689.4)倍したもので、別のGPU実行ではない。小さい24点RMSEでも各距離を等重みとしたMAPEでは順位が変わる。論文の角度別点モデルも今回のLambert点モデルと完全に同じではない。実測との残差を形状以外の近似と分離できず、この結果は今回のオフィスやAcuVividの実測誤差ではない。各点は `output-mixed85-viewer/panel_validation_24.csv`、再現は `python renderer/office_panel85_validate.py`。単体のNumPy中点積分は `python experiments/simulation/85-panel-convergence/check.py`。

## フルHD複合照明の独立seed比較

実験84と同じモデル・カメラ・露出、天井AcuVivid測定IES/SPD×4、卓上灯は発光面400 lm・CIE Aを仮定。1024 spp×16 seedを平均し16384 spp。初めの4 passは実験84、残り12 passを追加した。RTX 4070 Ti、Mitsuba CUDA spectral、深度16。16 passの描画時間合計234.636秒（追加12 passは187.398秒）、シーン準備・画像処理・書き出しは除外。9.0〜26.1秒/passに変動し、GPU共有状況などを統制したベンチマークではない。

前半8 seedと独立した後半8 seedを使い、後半8192 sppを有限参照として、前半1・2・4・8 seedの未処理画素Yと比較。参照Yが1e−6〜0.001の画素、全体の97.31%。相対RMSE/参照領域平均は1024 sppで0.091289、2048で0.068563、4096で0.053242、8192で0.043452。参照も有限なので真値に対する誤差ではなく、参照のノイズ床が残る。異なる標本数は同じ前半seedを含むため比較結果は相関している。

光源周辺を保護した3×3中央値で、前半8192と参照の差は0.036624（OptiXをかける前）。全16 seed画像で中央値を適用すると、同領域の平均Yは−0.237050%。表示用に更にOptiXを使用。どちらも非線形で細部を失い得るため、未処理の線形配列と同露出PNGも保存しビューアで切り替える。SDR発光部のクリップは残る。

## 対応データの探索

同一器具・近接照度と実写に関して、上記LEUKOS論文は可視LEDで強い候補だが、光度数表・室内校正実写は未確認。[TechnoTeam](https://www.technoteamvision.com/main/learn_more/application_notes/ray_data_measurement_of_an_led/index_eng.html) の同一LEDを測った近接レイデータと遠方配光の例では生レイファイル公開を未確認。[DOE CALiPER](https://www.energy.gov/sites/default/files/2023-09/ssl_caliper-guv-rd1-full.pdf) のLPM-22-05Aは同一器具の50 cm近接放射照度と205.1 cmでの方向値が公開されるが、UV-Cであり可視光オフィスの照度や色とは別。205.1 cmも真の遠方場と確認できない。

[IESのLM-91解説](https://ies.org/fires/the-use-of-near-field-data-for-accurate-modeling-of-horticultural-and-germicidal-applications/)では、使用距離向けの近接場測定から作ったIESをその距離・光中心点に適用する条件が説明されている。遠方測定IESを実寸面へ分布させるモデルと混同し、実寸面を再度適用して近接効果を二重に入れない。

## 再現

```
python renderer/office_measured83.py --lamp fluorescent --geometry-cache --asset-pbr --cc0-chair --lights both --desk-lm 400 --width 1920 --height 1080 --spp 1024 --passes 12 --depth 16 --seed 8501 --output renderer/output-mixed85-both
python renderer/office_mixed85_analyze.py
python renderer/office_panel85_validate.py
```

解析は実験84の `output-mixed84-both/pass-8401.npy`〜`pass-8404.npy` も使う。出力先には上書きがあるため、新規作業先で実行する。実測配光・材質・設置・卓上灯の条件は実験84のREADMEも参照。
