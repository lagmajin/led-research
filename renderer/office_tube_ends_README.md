# 管端、発光むら、HDRの比較

測定元と仮定は[実験76](../experiments/simulation/76-tube-hdr/note.md)。管端と発光むらは仮定で同一個体の実測配光ではない。再現には実験75の16枚も必要。

```powershell
python renderer/office_fetch.py
python renderer/lamp_spectra_fetch.py
python experiments/simulation/76-tube-hdr/check.py
foreach ($seed in 770..785) {
  foreach ($lamp in @('fluorescent','neon')) {
    python renderer/office_tube_ends.py --lamp $lamp --width 1920 --height 1080 --spp 1024 --depth 24 --seed $seed --output "renderer/output-ends-$lamp-seed$seed"
  }
}
python renderer/office_ends_analysis.py
foreach ($lamp in @('fluorescent','neon')) {
  python renderer/tube_hdr.py --input "renderer/output-ends-$lamp-fhd/room_linear.npy" --output "renderer/output-ends-$lamp-fhd/display"
}
python renderer/ends_viewer.py
```

`scene_linear.exr` は32 bit floatの相対線形sRGB。入力NPYからの保存と読戻しをビット一致で検査する。`compressed_*.png` は輝度を肩で圧縮し色域外を同輝度の中性軸へ移してsRGBに変換、`clip_*.png` は比較用の単純切り詰め。露出4と20は表示向け係数でありcd/m²・nitやHDR10の出力ではない。色域圧縮は色相・彩度を正確に保存しない。

比較ビューアの範囲外マスクは、赤が露出後に1を超える成分、青が負の線形RGB、紫が両方を示す。


## CC0モニター・ガラス版

[MintのCC0モデル](https://mint.gg/free-3d-models/desktop-computer-monitor)を一台導入し、UVテクスチャを使う。元GLBはSHA-256 `0e75757c18d34aaff96fdf02d3824a6563bfc5665bcbe6e71607a45e0eaabaae` で取得時検査し、再配布せず `renderer/local-data` に保存する。`trimesh` とPillowが必要。GPU分光描画時にはRGBテクスチャを分光へ変換する近似で、実測反射ではない。ガラスは屈折率1.52の薄い無吸収板を仮定。元の測定室と寸分違わず同じ材質ではない。

```powershell
python -m pip install trimesh pillow
python renderer/office_asset_monitor.py
python renderer/office_glass_check.py
foreach ($seed in 790..797) {
  foreach ($lamp in @('fluorescent','neon')) {
    python renderer/office_tube_ends.py --lamp $lamp --width 1920 --height 1080 --spp 1024 --depth 24 --seed $seed --cc0-monitor --glass --output "renderer/output-ends-asset-$lamp-seed$seed"
  }
}
python renderer/office_asset_analysis.py
foreach ($lamp in @('fluorescent','neon')) {
  python renderer/tube_hdr.py --input "renderer/output-ends-asset-$lamp-fhd/room_linear.npy" --output "renderer/output-ends-asset-$lamp-fhd/display"
}
python renderer/ends_viewer.py
```
