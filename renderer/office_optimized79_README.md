# CPUキャッシュと標本化による複合照明

[既存の複合照明](office_mixed_README.md)に、椅子1脚のCC0モデルとCPU形状キャッシュ、サンプラー選択を追加した。椅子は [Mint Office Desk Chair](https://mint.gg/free-3d-models/office-desk-chair) のCC0 GLBで、SHA256は `6e84b2a8843ccfb8ced0bde1d8af4535cbbf1ef511eb17dca00b3907863abfdd`。元CADの1脚のみを置き換え、残りはそのまま。ベースカラーのみ使用、光沢と室内寸法合わせは仮定。元のGLBはローカルに取得し、リポジトリへ同梱しない。他の机、テーブル、照明器具は既存のCC0モデルを使用する。

`--geometry-cache` は形状変換結果を入力・変換コード・設定・バージョンのハッシュで識別し、各ファイルと発光面積を検査して再利用する。無指定なら既存動作。初回生成とファイル検査の負担は残る。`--sampler multijitter` は多重ジッターを使う。Mitsubaが要求されたsppを丸める場合は停止する。`--passes` はシーンを共有して独立seedを積算する。フィルター済み画像は近似、未処理の線形EXRは相対値でありHDR10や実測輝度ではない。

GPU比較（それぞれ8 seed、256 spp、椅子を含む同じシーン）:

```powershell
foreach ($sampler in @('independent','multijitter')) {
  python renderer/office_mixed_lighting.py --lamp fluorescent --lights desk --desk-ratio .5 --width 1920 --height 1080 --spp 256 --depth 24 --seed 920 --passes 8 --cc0-chair --sampler $sampler --geometry-cache --output "renderer/output-fhd79-$sampler"
}
python renderer/office_sampler_fhd_check.py
```

完成画像（照明を分けた未処理線形和、比較の同時直接描画）:

```powershell
foreach ($mode in @('ceiling','desk','both')) {
  $count = if ($mode -eq 'ceiling') {4} elseif ($mode -eq 'desk') {8} else {2}
  $seed = if ($mode -eq 'ceiling') {940} elseif ($mode -eq 'desk') {950} else {960}
  python renderer/office_mixed_lighting.py --lamp fluorescent --lights $mode --desk-ratio .5 --width 1920 --height 1080 --spp 1024 --depth 24 --seed $seed --passes $count --cc0-chair --sampler multijitter --geometry-cache --output "renderer/output-optimized79-$mode"
}
python renderer/office_optimized79_analysis.py
foreach ($mode in @('ceiling','desk','both','sum','desk-filtered','sum-filtered')) {
  python renderer/tube_hdr.py --input "renderer/output-optimized79-$mode-fhd/room_linear.npy" --output "renderer/output-optimized79-$mode-fhd/display"
}
python renderer/optimized79_viewer.py
```

平滑化は卓上光のみ、Y>=0.01は保護する経験的なバイラテラル。別のseedによる半分ずつの画像で誤差を調べ、描画の厳密な結果の代わりには使わない。光源の絶対光束・蛍光灯や卓上灯の器具別実測配光は未校正で、画像は実写比較の結果ではない。研究の再現範囲・指標と制約は [実験ノート](../experiments/simulation/79-gpu-efficiency/note.md)。

時間比較は上記の後、各方式256 spp×4パス（seed 970〜973）を順次計測。多重ジッターは平均約6%遅く、同数標本当たりのノイズとのトレードオフがある。4回のみで実行順を交互にしておらず、一般的な速度差は断定できない。
