# 拡散デバッグの初回反射をループ外に分ける

分類: A（場合分けの式）+ B（第一面のみ特別扱い）+ E（有限精度・実時間）。タグ: 分光レンダリング、画像処理、光輸送、色彩。

## 問い

第一面の拡散BSDFを選ぶGPUデバッグ描画で、全バウンスに第一面用と通常用の両呼び出しを置く代わりに、第一面を分離すればGPU時間を減らせるか。同じ室内の机とテーブルの材質として、既存アセットの粗さと金属度を使うと見た目はどう変わるか。

## 前提

Mitsuba 3 CUDA spectral、RTX 4070 Ti 12GB、FHD、256 spp、深度24、蛍光灯形状と卓上灯を含む室内で卓上灯のみ発光、Gaussian再構成、`multijitter`。従来は各反射で第一面用と後続面用の `eval_pdf`、`sample` をそれぞれ呼び、maskで選択。新方式は第一面をループ外で処理し、後続は通常用だけを呼ぶ。光路生成・重み・MIS・最大深度・ロシアンルーレットと乱数の次元順は維持し、選んだ光源や画像仕様は変更しない。レンダリングとホスト配列化時間で、シーン準備・画像保存を含まない。

材質比較は `--asset-pbr`。CC0アセット付属glTFのmetallic-roughnessマップから緑チャンネルを粗さ、青を金属度とし、線形値で読み取る（[glTF仕様](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)）。テーブルの金属度係数は元の0。Mitsuba principled BSDFによる近似で、glTFシェーダーとの厳密な一致・実測BRDFではない。ベースカラーは既存変換を使用し、法線マップ・AO・実材の分光特性は未適用。比較は同一カメラ、光源、乱数seedのFHD 1024 spp×2、反射最大24。追加の1024 spp×2を重ねた4096 spp版も生成。

## 証明

深さ `d` で第一面用関数 `F_d`、後続用 `G_d` をそれぞれ評価した後に `(d==0)?F_d:G_d` を選ぶ処理は、`d=0` のみ `F_0` を呼び、`d>0` には `G_d` を呼ぶ処理と、評価が純粋で同じ引数・乱数を使う数学上の結果が等しい（A/B）。`n` 回の相互作用で各関数の呼び出し箇所は、BSDF評価とサンプルそれぞれ2n回からn回になる。ただし元のmaskは片方のlaneを無効にし、GPUコンパイラが呼び出しを最適化する可能性もある。API上の呼び出し数を実命令数や時間と同一視しない。

実装順序・GPU並列集計・交差判定の有限精度が変わると同じ乱数でも光路が分岐し得る。したがって数学上の条件付き恒等はbit一致を保証しない（E）。両実装の分布的一致は別条件・より多数のseedでも検査する必要がある。

## 数値検証

`python experiments/simulation/81-debug-speed/check.py` はNumPyの選択恒等式をassertし、保存されたGPU比較集計と材質画像の集計を表示する。GPU比較は `renderer/office_debug81_analyze.py`、単純拡散・光沢と直接発光の検査は `renderer/office_debug_split_validation.py`。FHD batchは同一プロセス内3 seedずつを旧→新の順、alternatingは旧→新、新→旧の2組を別プロセスで測定。画像の相対RMSEは旧画像の平均絶対RGBで正規化。画像差の最大値とノイズは同一量ではなく、画像はbit一致しない。

```text
bounces 24 old_eval_calls 48 new_eval_calls 24 old_sample_calls 48 new_sample_calls 24 values_bitwise_equal True
batch old_mean_sec 14.519783533 new_mean_sec 13.709386967 ratio 0.944186732 saved_percent 5.581327
paired old_mean_sec 5.415553950 new_mean_sec 5.183464600 ratio 0.957143932 saved_percent 4.285607
fhd_diffuse_1110 rmse 2.23304074274e-06 relative_rmse 0.001300443 max_abs 0.00225883722305
fhd_diffuse_1111 rmse 5.51844222195e-07 relative_rmse 0.000321131 max_abs 0.00071394443512
fhd_diffuse_1112 rmse 2.18452027111e-06 relative_rmse 0.001272199 max_abs 0.00224894285202
fhd_pair_1113 rmse 1.25405143246e-05 relative_rmse 0.007290244 max_abs 0.0231220722198
fhd_pair_1114 rmse 1.05030250073e-06 relative_rmse 0.000611105 max_abs 0.00139756282442
glass_remainder_1120 rmse 2.43504233611e-08 relative_rmse 0.000004979 max_abs 6.67572021484e-06
glass_remainder_1121 rmse 2.40606873322e-08 relative_rmse 0.000004916 max_abs 5.94914308749e-06
pbr_diffuse rmse 2.8402933432e-08 relative_rmse 0.000006432 max_abs 8.52346420288e-06
pbr_remainder rmse 2.02997957476e-08 relative_rmse 0.000003967 max_abs 4.76837158203e-06
pbr desk_roughness_mean 0.266578940 desk_metallic_mean 0.099443952 table_roughness_mean 0.484422366
pbr matched_previous_mean_y 0.009379752124 matched_new_mean_y 0.009425471421 change_percent +0.487425423 rms_over_mean 0.026201493
pbr_denoise roi_raw_rmse_over_mean 0.099450455 roi_filtered_rmse_over_mean 0.090245022 mean_change_percent +0.146427865
checks passed
```

`glass_remainder` はガラスを含む室内の補助パス640×360・128 spp、`pbr_*` は新材質の320×180・64 spp、同一seedの比較。素朴な拡散とroughplastic、カメラから見える直接発光は別途 `office_debug_split_validation.py` で検証。上記はすべて有限標本であり、最悪画素は5枚のFHD中 `max_abs=0.0231220722198`、同じseedの丸めの差を無視できるとは限らない。

材質チャンネルは `office_pbr_check.py` で元画像の対応画素とバイト一致、各マップ4隅のMitsuba線形サンプリングを検査した。材質画像の差はBSDF変更と光路標本変動を含み、実写との誤差ではない。`office_pbr_filter.py` の2群比較は別々の2048 sppを参照にした平滑化評価で、参照自体にもノイズがある。平滑化後の線形画像は近似であり、未処理EXRを別途保存する。

## 省略の効果

24反射を仮定した計数例では各BSDF呼び出しが48から24になり、各24回・50%減る。ただし実行時の有効lane数や生成コードは未測定。今回のFHD実測は3回ずつの平均で14.519783533から13.709386967秒、2組の交互計測で5.415553950から5.183464600秒。前者0.810396566秒・5.581327%、後者0.232089350秒・4.285607%の減少で、測定時のGPU負荷・コンパイル状態や少数試行に依存する。2方式を同品質で比較できたという意味ではない。大量の異なる光源パスにはなお個別描画が必要。

## 限界・次の問い

誤差はbit一致ではなく、まれな大きな画素差が残る。高光沢、透過、反射深度や異なるGPU・多数seedで分布差と収束を継続検証する。サブ秒から十数秒までタイミング変動があり、改善率を一般化できない。机・テーブルのPBRは元の法線やAOを使わず、principledも実測・glTF完全互換ではない。窓外の環境、画面表示、小物、材質の空間変化は不足しており、実写や実測照明との一致を主張しない。次は単一光路から発光体別AOVを同時出力し、メモリ帯域・推定分散・GPU時間を別々に測る。
