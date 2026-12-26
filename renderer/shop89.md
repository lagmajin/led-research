# 89 窓の奥に客席とバーを置く

[88の準備と表示条件](outdoor_neon88.md)を引き継ぐ。追加依存は requests。実行例はリポジトリ直下から。出力先が既にあると描画は停止する。前回の night.png が残っていればビューアに同じ領域を上下で比較するボタンが出る。

```
python renderer/shop89_fetch.py
python renderer/outdoor_neon88.py --cafe --spp 1024 --passes 8 --seed 8901 --output renderer/output-outdoor89-final
python renderer/outdoor_neon88_view.py --cafe
```

## CC0素材と変換

[Poly Haven のライセンス](https://polyhaven.com/license)に従う。[テーブル・チェア](https://polyhaven.com/a/outdoor_table_chair_set_01)、[ワインボトル](https://polyhaven.com/a/wine_bottles_01)、[鉢植え](https://polyhaven.com/a/potted_plant_02)、[丸いバーチェア](https://polyhaven.com/a/bar_chair_round_01)の1K glTFを取得する。実体は同梱しない。35ファイルのSHA-256が変わったら停止する。基準ファイルは shop89_fetch.json。

glTFの上方向をYからZへ回転し、接地位置と向きを調整。形状とベースカラーを使い、粗さを共通化した。ボトルのガラスは暗い緑の不透明材で代用し、テクスチャなしの中身は除いた。両面指定を落とすと葉の裏が黒くなったため、両面指定を反映した。店内素材の法線マップ、透過や葉の内部散乱は未再現。

4種類のモデルの部品数は順に3、12、3、1。配置数は4、16、4、4。220個を個別定義する代わりに19個のメッシュを共有し、220個の変換付き参照を置いた。GPU内部の格納量や速度が同率で変わるとは限らない。

## 光輸送と限界

中央4区画の発光板と背面を除去し、窓の奥5 mに壁を建てた。手前の席、カウンター、奥の棚に加え、球状灯6個、天井面光源6枚と棚照明3枚を配置した。光量・色・家具配置は演出値。実物の器具や店舗の再現精度は未検証。[近接配光の調査](../research/89-nearfield.md)。

カメラとネオンと路面は88と同条件。室内の光源も変わるため新旧の差は奥行きだけに帰属できない。[正対カメラの視差検算](../experiments/simulation/89-window-parallax/note.md)。線形EXRは単純平均で、表示PNGには88と同じ外れ値除去と高輝度圧縮を使う。散乱は表示用で人眼の実測に基づかない。

最終版の1920×1080、CUDA分光、1024 spp×8回の描画区間は合計147.819秒。シーン準備・ファイル出力・試作の時間を除く。
