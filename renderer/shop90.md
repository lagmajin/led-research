# 90 雨上がりのバーと放電縞

[89の準備](shop89.md)の後に実行する。Python環境は89と同じ。出力ディレクトリの再利用はしない。

```
python renderer/shop90_fetch.py
python renderer/outdoor_neon88.py --bar --cycles .2 --spp 1024 --passes 8 --seed 9001 --output renderer/output90-street
python renderer/outdoor_neon88.py --bar --cycles 1 --spp 1024 --passes 1 --seed 9001 --output renderer/output90-uniform
python renderer/outdoor_neon88.py --bar --cycles .2 --counter --spp 512 --passes 8 --seed 9001 --output renderer/output90-counter
python renderer/shop90_view.py
```

## 店内

追加の[Poly Haven CC0](https://polyhaven.com/license)は[木床](https://polyhaven.com/a/wood_floor_worn)の2Kカラー・粗さ・法線、[クロワッサン](https://polyhaven.com/a/croissant)と[ノート](https://polyhaven.com/a/binder_notebook)の1K glTF形状とカラー。取得元とSHA-256は shop90_fetch.json に保存。カップ、コーヒー、皿は回転体などで自作した。ボトルは89のガラス形状に屈折率1.52の誘電体を使い、緑と透明で界面透過色を変更。厚みに応じた吸収やワインの液体界面を含まない。店内の光量や配置は実測していない。

## ネオン

[実験90の露光積分](../experiments/neon/90-striation-exposure/note.md)に従い、--bar で端面なしの12角柱の側面を長さ12 mm以下に分割。屈曲点の隙間・重なり、閉曲線での位相の継ぎ目が残り得る。--cycles は露光に含む周期数。既定値1で一様、0.2で試験用の移動縞、0で瞬時。空間波長180 mm、変調度48%は実物から推定していない。各帯で共通のGetty相対SPDを使い、380–730 nm・1 nm格子、CIE 1931 2°でランバート側面合計4400 lmに再規格化。遮蔽後の光束や放電効率は保証しない。

## 表示

output90-street/viewer.html で散乱あり・なしを切り替える。線形EXRは8パス単純平均。PNGは88と同じ上下各1パス除外、負値切捨て、街路倍率1550、客席950、白寄せと高輝度圧縮。bands.png は両条件ともseed 9001の1024 spp、同じ切り抜きで赤成分を0～0.075の範囲で線形に表示する。これは低倍率の診断像で、測光輝度でも実写でもない。比較の抽出条件は一様時の線形赤が0.028超の画素。パスの乱数系列は完全一致を保証しない。[近接配光と実写の探索](../research/90-nearfield.md)。

low.png は同じ切り出しの倍率46、散乱なしの圧縮表示。比較対象11749画素で、縞あり／一様の線形赤の比の5、50、95百分位は0.55185、1.00048、1.44684。CUDA分光1920×1080、描画区間は街路8192 sppで155.910秒、一様1024 sppで15.870秒、客席4096 sppで138.054秒。準備と保存を除く。
