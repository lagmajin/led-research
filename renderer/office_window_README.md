# Task70 窓を通る拡散昼光

[Task70 参照室データ](https://doi.org/10.5281/zenodo.20344638)（Geisler-Moroder ほか、CC BY 4.0）の Lab 518 `glazing` CAD 面と `BauIng_518_Window_t_vis.csv` を使う。後者は OPTICS による窓システムの計算値であり、窓の現地実測スペクトルではない。原表 380–780 nm / 5 nm、反射率と共通の380–730 nmを使用。Mitsuba の CIE D65 昼光分布と窓の分光透過率の積を、窓のCAD面が室内へ均一放射するものと近似する。

```python
import office_window as ow
ow.write_glazing(rh, output/'meshes/window.ply')
scene['window'] = ow.diffuse_daylight_entry(mi, output/'meshes/window.ply', scale=0.04)
```

`mi` は spectral variant を選択済み、`rh` は rhino3dm。見えている窓は外景でなく明るく均一な面光源。空は全方向・全位置一様、透過率は方向に依存しない近似であり、反射と直射日光・屋外遮蔽物は省略。`scale` は器具に対する相対値で物理的な昼光の強さには未校正。面光源は通常の光源サンプリングを使用し、室内の机や椅子による遮蔽と間接反射を計算する。

`python renderer/office_window_check.py` は分光透過率範囲と薄い誘電体の法線透過率での補正を確認し、生成済み `window_surface.ply` があれば CAD から抽出した2面4三角形の合計面積6.191797474501052 m²と室内向き法線も検査する。実際の面光源はガラスではないので、この薄い誘電体の数式検査は代替 `glass_bsdf()` 用である。

`python renderer/office_window_preview.py` は窓面光源のみの320×180・128 sppの試験画像を出し、有限値と正の平均値を検査する。これは同一実室の照度・写真との一致、ノイズ収束、透明窓の近似の妥当性を証明しない。
