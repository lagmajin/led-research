# 発光体別デバッグパス

`office_mixed_lighting.py` で `--emitter` に `tube00`, `tube01`, `tube10`, `tube11`, `desk`, `all` を指定できる。蛍光管は位置 `(2.19,19.99)`, `(2.19,21.49)`, `(4.39,19.99)`, `(4.39,21.49)` の順。選ばれない光源も遮蔽物として残す。`--lights` と矛盾した指定はエラー。

`--debug-diffuse` はカメラから最初の表面での**拡散反射成分**。その後の鏡面・拡散・透過と多重反射は含む。カメラから直接見える発光、第一面がガラスや鏡面の経路は含まない。`--debug-remainder` は第一面のそれ以外と直接見える発光。分光計算したRGBの線形EXRとNPYを出力する。個別パスを独立描画すると有限標本では足し戻しにノイズが残る。PNGは表示用に変換されるので、合成はEXRまたはNPYを使う。元の指定を変えなければ標準のパストレーサーを使う。

```powershell
python renderer/office_mixed_lighting.py --lamp fluorescent --lights both --emitter desk --debug-diffuse --desk-ratio .5 --width 1920 --height 1080 --spp 256 --depth 24 --seed 1040 --sampler multijitter --geometry-cache --cc0-chair --output renderer/output-debug80-desk
# 補助パス、管1、または全光源を描くには --debug-remainder / --emitter tube00 / --emitter all を使用。
python renderer/office_debug_validation.py
```

`room_linear.exr` がデバッグ出力、`preview.png` は簡易表示。FHDの全光源比較とビューアを再現するには、上と同じ条件で `--emitter` に上記の6種類を指定して、それぞれ `renderer/output-debug80-<名前>` に出力し、次を実行する。

```powershell
python renderer/office_debug_export.py
```

標本数256の例は暗部でノイズが目立つ。光源ごとに描き直すので全パス取得は1パスより時間がかかる。拡散と残りの加算、光源の加算、材質の検証条件と限界は [実験ノート](../experiments/simulation/80-emitter-debug/note.md)を参照。

旧版の Python/Dr.Jit インテグレーターは通常の組み込みパストレーサーより遅い場合がある。RTX 4070 Ti・FHD・256 spp・卓上灯の2回平均では描画・配列化が通常6.24秒、拡散15.71秒だった（成分は異なり、少数試行・順次計測）。

現在の既定実装は第一面の処理を分離した `split`。旧版は `--debug-implementation legacy` で選択できる。少数試行の速度と有限精度の比較は [office_pbr81_README.md](office_pbr81_README.md) を参照。
