# 管のアンチエイリアスとCC0家具

[実験77](../experiments/simulation/77-antialias-assets/note.md)の条件。CC0の[MINTソファー](https://mint.gg/free-3d-models/white-modern-sofa)と[モニター](https://mint.gg/free-3d-models/desktop-computer-monitor)を使用する。元GLBは各取得時にSHA-256を照合し `renderer/local-data` に保存。`trimesh` とPillowが必要。base-color以外のPBRマップは未使用で実測反射率ではない。

```powershell
python -m pip install numpy mitsuba rhino3dm trimesh pillow
python renderer/office_fetch.py
python renderer/lamp_spectra_fetch.py
python renderer/office_asset_monitor.py
python renderer/office_asset_sofa.py
python renderer/office_uv_check.py
python renderer/office_filter_check.py
python experiments/simulation/77-antialias-assets/check.py
foreach ($seed in 810..813) {
  foreach ($lamp in @('fluorescent','neon')) {
    python renderer/office_tube_ends.py --lamp $lamp --width 1920 --height 1080 --spp 1024 --depth 24 --seed $seed --cc0-monitor --cc0-sofa --glass --filter gaussian --output "renderer/output-quality-$lamp-seed$seed"
  }
  python renderer/office_tube_ends.py --lamp fluorescent --width 1920 --height 1080 --spp 1024 --depth 24 --seed $seed --cc0-monitor --cc0-sofa --glass --filter gaussian --camera lounge --output "renderer/output-quality-lounge-seed$seed"
}
foreach ($seed in 810..811) {
  python renderer/office_tube_ends.py --lamp fluorescent --width 1920 --height 1080 --spp 1024 --depth 24 --seed $seed --cc0-monitor --cc0-sofa --glass --filter box --output "renderer/output-quality-box-seed$seed"
}
python renderer/office_quality_analysis.py
foreach ($name in @('fluorescent','neon','lounge')) {
  python renderer/tube_hdr.py --input "renderer/output-quality-$name-fhd/room_linear.npy" --output "renderer/output-quality-$name-fhd/display"
}
python renderer/office_filter_compare.py
python renderer/quality_viewer.py
```

画素フィルターはboxからgaussian（σ=0.6、半径2.4画素）へ切り替え。輪郭は滑らかになる代わりにぼける。保持される線形EXRは相対スケールでHDR10の絶対nit出力ではない。以前の形状・向きの再現には `ea75e58` 時点の実装が必要。
