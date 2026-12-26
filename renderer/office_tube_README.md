# 円筒管の比較を再現する

出典、仮定と検証は[実験75](../experiments/simulation/75-tube-render/note.md)。Task70室を元にした理想円筒で、両光源に対応する同一個体の実測配光は未取得。元スペクトルは再配布せず、実験74の取得スクリプトがハッシュを確認する。

```powershell
python renderer/office_fetch.py
python renderer/lamp_spectra_fetch.py
python experiments/simulation/75-tube-render/check.py
foreach ($seed in 750..765) {
  foreach ($lamp in @('fluorescent','neon')) {
    python renderer/office_tube_compare.py --lamp $lamp --width 1920 --height 1080 --spp 1024 --depth 24 --seed $seed --output "renderer/output-tube-$lamp-seed$seed"
  }
}
python renderer/office_tube_analysis.py
foreach ($lamp in @('fluorescent','neon')) {
  python renderer/view_display.py --input "renderer/output-tube-$lamp-fhd/room_linear.npy" --output "renderer/output-tube-$lamp-fhd/display" --exposure 20
}
```

`view_display.py` の viewer は仮のグレアと表示変換を切替可能。sRGB色域外成分と発光面の明部はクリップされる。円筒は端面を省いている。
