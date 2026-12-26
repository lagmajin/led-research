# 分光の室内レンダラー

床・壁・球が見える室内を、蛍光灯の実測分光と材質の実測反射率で描画する。床の光沢とグレアはパラメータを仮定したモデル。CPU と NumPy を使用する。

## 描画

リポジトリのルートで実行する。

```sh
python renderer/render.py --width 384 --height 288 --samples 256 --bounces 6 --gloss 0.12 --glare both
```

`renderer/output/` に線形画像 `room_linear.npy`、グレアのオン・オフ画像と比較画像、切替画面 `viewer.html` を出力する。`--glare on` または `off` なら指定した画像だけを出す。`--output` で出力先、`--seed` で乱数を変更できる。`--bounces` は 0–12、`--gloss` は 0–1 の範囲。

配光を指定しない場合は相対強度が全方向で一定の仮定。対応する角度配置の EULUMDAT を持っている場合は、`--profile path/to/fixture.ldt` を加える。現在対応するのは 4 象限対称、C 方向 100 点・3.6° 刻み、γ 方向 0–114°・1° 刻み、照明器具 1 個の特定形式だけ。非対応ファイルは拒否する。測定範囲外の γ>114° は 0 と仮定し、強度は最大で正規化する。入力の権利と測定条件は利用者が確認する。器具と SPD が別データなら組み合わせは仮想であり、絶対光束や実在する器具を再現したものではない。

## 散乱だけを切り替える

保存した線形画像から再描画せずに表示を作る。

```sh
python renderer/view.py --input renderer/output/room_linear.npy --glare both --amount 0.18
```

`--glare on` / `off` / `both`、`--amount 0..1`、`--exposure`、`--output` を指定できる。`both` では `viewer.html` のボタンで画像を切り替えられる。グレアは仮定した 2 個の正規化ガウスで線形光の一部を再分配する表示であり、眼の実測 PSF や実際の順応ではない。幅は画像ピクセル単位のため、解像度を変えると視角に対する幅が変化する。黒い画面外からの光は含まず、光源本体は画像に描かない。

## 物理と限界

- 壁・床には [TU Berlin の反射率](../experiments/simulation/58-measured-surfaces/DATA-LICENSE.md)、色変換には [CIE 1931 2° 表](../experiments/simulation/57-cie-multibounce/CIE-DATA-LICENSE.md)、光源には[蛍光灯 SPD](../experiments/fluorescent/52-measured-temperature-spd/DATA-LICENSE.md)を使用。波長刻みは光源の約 0.42–0.48 nm の不等間隔。
- 球は WC9 と同じ仮想拡散材。床の光沢は Phong 型の仮定であり実測 BRDF ではない。床の測定反射率は方向分解されておらず、鏡面項を追加したモデル全体の測定との一致やすべての入射角でのエネルギー保存は未検証。
- 前壁はカメラには表示せず、光輸送では存在する。光源は点光源でその表面は表示しない。有限の間接反射・標本数、sRGB 外のクリップ、画面外の光を省く誤差がある。
- サブエージェントが行った独立した [CIE 視覚モデルの研究](../experiments/vision/60-ocular-glare/note.md)は等価光幕輝度を扱う。描画画像には絶対輝度と視角の校正がないため、現時点では表示用フィルタをそのモデルと同一視しない。

`python renderer/check.py` で光の保存と散乱率 0 の恒等を確認する。
