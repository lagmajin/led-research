# Task 70 窓の方向別透過と直射日光

[Task 70 の参照モデル v2](https://doi.org/10.5281/zenodo.20344638)（CC BY 4.0）の `T70_Office/window/CSV/Bauing_ILM_Lamelle_XXX.csv` から「Visible Tf」行列を抽出した。これはブラインドなし窓の WINDOW による**計算**結果であり、現場での実測ではない。Klems full の145×145の行列で、非ゼロは対角成分のみ。各角度区分について対角の BSDF 値にその区分の射影立体角 `π(sin²θmax−sin²θmin)/区分数` を掛けて区分別透過率を得る。`office_directional_window.csv` は角度帯と可視光の透過率9行の派生データ。取得済み ZIP からの再生成:

```powershell
python renderer/office_directional_window.py --archive C:/path/to/Models.zip
python renderer/office_directional_window_check.py
python renderer/office_sun_test.py
```

ZIPはSHA-256を検証する。0–5°の透過0.661163570279に対して、35–45°は0.584487295727、65–75°は0.235580925722。Klems区分内は一定で、その境界でステップ状に変わる。可視帯域の透過係数の比を、OPTICS 計算の法線入射分光透過率に乗じる。波長と角度を分離可能という近似で、角度別分光透過の独立測定ではない。

## 使い方

Mitsuba spectral variant選択後、既存の room scene では旧 `window` 面光源を除く。CADの部屋の窓開口がそのまま残る。既存の measured area light も追加する場合:

```python
import office_directional_window as ow
import office_light
mi.set_variant('cuda_ad_spectral')
ow.register(mi)
office_light.register()
scene.update(ow.scene_entries(mi, sky_scale=.04, sun_scale=.14))
s = mi.load_dict(scene)
office_light.prepare_scene(s)
ow.prepare_scene(s)
image = mi.render(s, seed=..., spp=...)
```

`sky_scale` は全天一様D65の放射輝度、`sun_scale` はD65形状の平行光照度に対する相対倍率で、どちらも仮定で絶対校正はない。天空は標準 environment emitter の均一立体角標本、直射は方向光の直接標本を用い、室の窓枠や家具で遮蔽される。窓自体は幾何学的に開口で、ガラス反射・屈折・外景・周辺の屋外建物・ブラインドは省く。太陽の角度径もゼロ。空全体に窓透過の角度係数を適用するため、窓以外に開口があるシーンには不適用。環境光サンプリングには窓ポータルを使っておらず、ノイズが多くなることがある。

窓CAD面は水平法線の外向きが概ね `(-1,+0.01396,0)`。仮に +X を東・+Y を北とすると方位270.7998°で、[Task70 公開報告](https://task15.iea-shc.org/Data/Sites/1/publications/T70.C4.2_ReferenceRooms_20260720.pdf)の方位270.8°と整合する。太陽への仮定方向 `(-0.7424038765,-0.3461886131,0.5735764364)` は方位245°・高度35°、同地点の緯度47.2640926°で必要な赤緯は+10.7402°と成立範囲内。窓入射角42.4812°、相対透過0.8840283。日付、時刻、天候、日射照度は測定条件ではない。

CUDA の角度係数を独立するNumPyの値と11方向で比較すると最大差3.267857950906006e-08。独立な一様半球標本100万本の照度積分1.4616514062069128 ± 0.001171830543497385に対し、環境光のGPU一様球サンプリング20万本では1.4674315 ± 0.004945553045614743（seed 7101、標準誤差、5合成標準誤差以内）。これは設定した角度モデルと標本化の検査で、実際のガラスの測定・画像の物理的一致を保証しない。

同じseedの480×270・128 sppの室内小試験で、直射あり−なしの平均線形輝度差は0.001261001057349594、差が0.002を超えた画素は19895。レンダリング雑音を含む条件付きの動作確認である。

背景可視の `eval` 側も `python renderer/office_directional_window_eval_check.py` で検査した。視線0°/40°/70°の線形輝度比は1 / 0.88402818 / 0.35631258、角度表の比は1 / 0.88402828 / 0.35631262。したがって直接光の抽選とカメラから見える天空の両経路で同じ係数を使用する。
