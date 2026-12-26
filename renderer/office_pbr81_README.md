# 拡散デバッグの高速化とPBR素材

`--debug-diffuse` / `--debug-remainder` の既定実装は、第一面のBSDFを別に処理する `split`。旧方式は `--debug-implementation legacy`。光路の数学的な場合分けは同じだが、浮動小数点と経路選択が変わるためbit一致しない。RTX 4070 Ti、卓上灯、FHD 256 sppの少数測定では4〜6%程度短かったが環境に依存する。画像比較や再現コマンドは [実験](../experiments/simulation/81-debug-speed/note.md)。

`--asset-pbr` は、すでに取得するCC0机・テーブルのglTF材質マップを使用する。粗さ=G、金属度=Bの線形値として1チャンネルの画像を生成し、机は両者、テーブルは粗さと元の金属度0をMitsuba `principled` に設定。既存 `roughplastic` とはモデルが異なり、glTF完全互換や測定済みBRDFではない。法線マップとAOは未使用。指定しないと以前の見た目のまま。

```powershell
python renderer/office_mixed_lighting.py --lamp fluorescent --lights both --desk-ratio .5 --width 1920 --height 1080 --spp 1024 --depth 24 --seed 960 --passes 2 --cc0-chair --sampler multijitter --geometry-cache --asset-pbr --output renderer/output-pbr81-both
python renderer/office_mixed_lighting.py --lamp fluorescent --lights both --desk-ratio .5 --width 1920 --height 1080 --spp 1024 --depth 24 --seed 962 --passes 2 --cc0-chair --sampler multijitter --geometry-cache --asset-pbr --output renderer/output-pbr81-extra
python renderer/office_pbr_check.py
python renderer/office_pbr_compare.py
python renderer/office_pbr_filter.py
```

比較スクリプトには以前の同一seedの `renderer/output-optimized79-both/pass-960.npy` と `pass-961.npy` が必要。ビューアは同じ2048 sppの二方式、単体画像は新材質4096 spp。フィルタ版は非線形近似、未処理線形EXRは `output-pbr81-authored-4k/room_linear.exr`。GPU画像比較は `office_debug81_analyze.py`、単純材質の検証は `office_debug_split_validation.py`。
