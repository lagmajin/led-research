# オフィスへの同一LED実測配光の統合

SIRS AcuVivid ACUVIVID-24CV55-4016 の [UL試験11714176.22](https://sirs-e.com/wp-content/uploads/2017/04/lm79-photometric-acuvivid-5500.pdf) に対応する絶対IESとSPDを使用する。試験は絶対測光。元ファイルは再配布条件が未確認のため含めず `python renderer/fetch_acuvivid.py` でメーカーから取得する。SPD XMLの試験番号欄は空で、ファイル名・型番・試験機関で照合している。照射角によるスペクトルの違いは不明。

4本を元オフィス内に新規配置し、試験に記された発光面11.75×0.5 inch（0.29845×0.0127 m）を使う。支持板は厚さ3 mm、反射率0.3の仮形状で、実器具の外装CADではない。発光面内の位置と波長の分布は一様、C0はワールドX方向という仮定。配光は far-field 測光表から面内一様の方向依存輝度 I/(A cosθ) を構成する近似であり、近接場の実測輝度を復元したものではない。元の蛍光灯の器具、昼光、卓上灯は消灯・置き換えた。元オフィスの家具・薄いガラス・材質とカメラは残る。卓上灯は画面にあるが消灯中。

IESの全方向積分は328.666019 lm、法線光度110.6 cd。SPDをCIE 1931 2°の1nm表で380–730nm積分した光束は329.327055 lm（波長範囲380–780nmなら329.329992 lm）。本実装はIESの絶対光度を基準にSPDを正規化し、光度・光束を二重適用しない。4本の総光束は約1315 lm。比較のLambert面は同じ寸法・光束・SPDを用いる。測定誤差、面内分布、実機の向きや外装と放射の相関は別途必要。

## 実行

```
python renderer/fetch_acuvivid.py
python renderer/office_measured83_calibration_check.py
python renderer/office_measured83.py --lamp fluorescent --geometry-cache --asset-pbr --cc0-chair --lights ceiling --width 1920 --height 1080 --spp 1024 --depth 16 --probe-samples 131072 --seed 8301 --photometry-mode measured --output renderer/output-measured83-ies
```

`--lamp fluorescent` は旧シーン構築の互換引数であり、天井灯のSPDは常にAcuVividを使用する。`--photometry-mode lambert` で等光束の比較。異なるディレクトリにseed 8302の測光モードを保存し、`python renderer/office_measured83_denoise.py` と `python renderer/office_measured83_viewer.py` を実行すると比較表示を作る。出力先に既存ファイルがある場合は上書きするため、新規ディレクトリを使う。

## 結果と限界

GPU RTX 4070 Ti、Mitsuba CUDA spectral、1920×1080、1024 spp/seed、path深さ16。IES画像はseed 8301/8302の2回、Lambertは8301の1回。GPU描画時間はIES 21.6秒 / 33.1秒、Lambert 33.2秒（前処理を除く、共存負荷やJITを統制した性能比較ではない）。ビューアのOptiX画像は生の2 seed平均にかけた表示用近似で、火花状ノイズが残る。元の線形配列は各出力ディレクトリにある。表示は固定倍率1000とsRGBクリップで、絶対露出や実写写真との比較ではない。照明自体は飽和して表示され得る。

机上 z=18.97 m の 7×7、x=3.65–4.40 m、y=20.99–21.24 m。空間点で上向き半球照度を算出。直射は各面64×64中点と遮蔽判定、間接は131072経路/点/seed、直接光源へのカメラ経路を除いて加算する。IESの2 seed平均は56.518264 lx（19.280283–68.521201）、Lambert 1 seedは54.179885 lx（19.171706–65.356440）。差は平均2.338379 lx、Lambert平均比4.315954%、49点の差のRMS 2.474871 lx。IESの2 seed間の点別差RMSは0.230947 lx。直接の64×64と128×128の差は49点RMS 0.015934 lx、最大0.074643 lx。材質や家具・近接場仮定の誤差を含まない数値比較であり、測定照度との誤差でも規格適合判定でもない。

GPU補間の比を10000方向で独立NumPy補間と比較した最大絶対差0.000111900。単位スペクトルの半球サンプリングは正規化Y 1.0008866（期待1）。小発光面の高輝度は画像の分散を増やし、特に見え方は収束確認不足。固定露出・波長非依存配光・仮想配置・窓と材質・遮蔽の影響に注意する。実測位置・照度・同一条件の写真による検証、形状と発光分布の独立測定、角度重要度サンプリング、光源寄与のノイズ低減が次の課題。
