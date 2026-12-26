# 複合照明シーン

[実験78](../experiments/simulation/78-mixed-light/note.md)に条件と測定結果。天井は蛍光灯の相対実測SPD、卓上灯はCIE標準光Aで、両方とも器具自身の配光測定ではない。卓上灯の光束係数は遮蔽前0.5。机1台、コーヒーテーブル1台、モニターもう1台、卓上器具をCC0形状で追加する。RGB材質を分光へ変換した近似で実測材質ではない。

```powershell
python -m pip install numpy mitsuba rhino3dm trimesh pillow cupy-cuda12x
python renderer/office_fetch.py
python renderer/lamp_spectra_fetch.py
python renderer/office_asset_monitor.py
python renderer/office_asset_sofa.py
python renderer/office_mixed_assets.py
# 初回の描画が CIE A の1nmデータを取得しMD5を照合
foreach ($seed in 830..837) {
  python renderer/office_mixed_lighting.py --lamp-facing away --lamp fluorescent --lights ceiling --desk-ratio .5 --width 1920 --height 1080 --spp 1024 --depth 24 --seed $seed --output "renderer/output-mixed-ceiling-seed$seed"
}
foreach ($seed in 830..845) {
  python renderer/office_mixed_lighting.py --lamp-facing away --lamp fluorescent --lights desk --desk-ratio .5 --width 1920 --height 1080 --spp 1024 --depth 24 --seed $seed --output "renderer/output-mixed-desk-seed$seed"
}
foreach ($seed in 850..853) {
  python renderer/office_mixed_lighting.py --lamp-facing away --lamp fluorescent --lights both --desk-ratio .5 --width 1920 --height 1080 --spp 1024 --depth 24 --seed $seed --output "renderer/output-mixed-both-seed$seed"
}
python experiments/simulation/78-mixed-light/check.py
python renderer/office_mixed_check.py
python renderer/office_mixed_analysis.py
python renderer/office_mixed_bilateral.py
# OptiXでの比較も必要な場合:
python renderer/office_mixed_denoise.py
foreach ($mode in @('ceiling','desk','both','sum','desk-filtered','sum-filtered')) {
  python renderer/tube_hdr.py --input "renderer/output-mixed-$mode-fhd/room_linear.npy" --output "renderer/output-mixed-$mode-fhd/display"
}
python renderer/mixed_viewer.py
```

`sum`は未処理の線形画像の和。`sum-filtered`は卓上寄与を非線形バイラテラルで平滑化した近似で、検証値の代用にはしない。`both`は異なるseedの直接同時点灯。全モードで同じ白点と露出を使う。相対線形EXRはHDR10や実測nitではない。画像、ダウンロード素材、元データはローカルに生成する。

上記の測定結果は卓上灯がカメラから奥向き（`--lamp-facing away`）の設定。標準設定 `toward` は発光面がカメラから見える向きで、形状による影が変わるため再描画が必要。

## 発光面をカメラへ向けた版と所要時間

`--lamp-facing toward` は照明器具を180°回し、発光面をカメラから見えるようにする。`--passes` は同じシーンを再構築せずに複数seedを描画する。元向きの結果とは光路が異なる。

```powershell
python renderer/office_mixed_lighting.py --lamp fluorescent --lights ceiling --lamp-facing toward --desk-ratio .5 --width 1920 --height 1080 --spp 1024 --depth 24 --seed 860 --passes 4 --output renderer/output-mixed-front-ceiling
python renderer/office_mixed_lighting.py --lamp fluorescent --lights desk --lamp-facing toward --desk-ratio .5 --width 1920 --height 1080 --spp 1024 --depth 24 --seed 870 --passes 8 --output renderer/output-mixed-front-desk
python renderer/office_mixed_lighting.py --lamp fluorescent --lights both --lamp-facing toward --desk-ratio .5 --width 1920 --height 1080 --spp 1024 --depth 24 --seed 880 --passes 2 --output renderer/output-mixed-front-both
python renderer/office_lamp_visibility.py
python renderer/office_mixed_front_analysis.py
foreach ($mode in @('ceiling','desk','both','sum','desk-filtered','sum-filtered')) {
  python renderer/tube_hdr.py --input "renderer/output-mixed-front-$mode-fhd/room_linear.npy" --output "renderer/output-mixed-front-$mode-fhd/display"
}
python renderer/mixed_front_viewer.py
```

`office_lamp_visibility.py` は元向きデータも必要。新しい平滑化版は光源付近のY>=0.01では処理せず、0.005〜0.01で遷移する。この閾値は今回の試行で決めた演出的近似。点灯状態と未処理・平滑化をビューアで切替できる。実行時間の内訳は実験ノートを参照。
