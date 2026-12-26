# 実測由来スペクトルの同条件比較

出典・近似・権利上の制限は [実験74](../experiments/simulation/74-lamp-comparison/note.md)。元アーカイブのハッシュを固定しローカルに展開する。Getty参照表とHdM測定は同一器具の配光ではなく、両方でTask70の別器具の測定配光を代用する。

```powershell
python renderer/office_fetch.py
python renderer/lamp_spectra_fetch.py
python experiments/simulation/74-lamp-comparison/check.py
foreach ($lamp in @('fluorescent','neon')) {
  python renderer/office_lamp_compare.py --lamp $lamp --width 1920 --height 1080 --spp 1024 --depth 24 --daylight-scale 1e-10 --seed 740 --output "renderer/output-lamp-$lamp-fhd"
  python renderer/office_lamp_compare.py --lamp $lamp --width 1920 --height 1080 --spp 1024 --depth 24 --daylight-scale 1e-10 --seed 741 --output "renderer/output-lamp-$lamp-fhd-depth24"
  python renderer/office_lamp_compare.py --lamp $lamp --width 1920 --height 1080 --spp 1024 --depth 2 --daylight-scale 1e-10 --seed 741 --output "renderer/output-lamp-$lamp-fhd-depth2"
  foreach ($seed in 742..747) {
    python renderer/office_lamp_compare.py --lamp $lamp --width 1920 --height 1080 --spp 1024 --depth 24 --daylight-scale 1e-10 --seed $seed --output "renderer/output-lamp-$lamp-fhd-seed$seed"
  }
}
python renderer/office_lamp_analysis.py
```

画像の合成と direct depth 2 の比較に用いた出力ディレクトリ名は `office_lamp_analysis.py` を参照。`--daylight-scale 0` は既存Mitsuba regular分光のゼロ分布例外を起こすため、微小正値を指定する。sRGB色域外はプレビューで切り捨て。`view_display.py` のviewerで仮のグレアをオンオフ可能。
