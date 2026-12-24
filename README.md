# led-research — 3DCG のための発光モデル研究

LED・蛍光灯・ネオン・白熱灯などの発光体を、3DCG の光源として描くための
基礎理論と発光モデルを確かめるリポジトリ。

## 問い

発光体を CG で再現するとき、「どの物理過程を残し、どれを省いてよいか」を
**証明**と**数値検証**の 2 段で判定する。

1. **物理**: 放射 (黒体)・放電 (輝線)・蛍光体変換などの基礎過程
2. **分光**: 分光分布 (SPD) をどう表すか
3. **色**: 色度・色温度・演色性・メタメリズム
4. **CG モデル**: 光源モデル (点・線・面・調光・時間変化) にどう落とすか

## 発光体ごとの基礎理論と CG モデル

| 発光体 | 物理 | 分光の特徴 | CG モデルの要点 | 実験 |
|---|---|---|---|---|
| 白熱灯・ハロゲン | 熱放射 (黒体・灰色体)、εσT⁴。ハロゲンは石英バルブ + ハロゲンサイクルで 3000 K | 連続スペクトル、可視域は約 10–13% | 放射率は色度から消える。調光は T = T0 p^(1/4) で赤くなる。ハロゲンは同じ光束・コイルで輝度は同じ、色だけ 3000 K になりワイヤ面積は 0.60 倍 | 01, 06, 07 |
| 蛍光灯 | 水銀放電 + 蛍光体 | 輝線 + 広帯域 3 バンド | 3 値 (XYZ/RGB) では演色性が決まらない (メタメリズム) | 02, 06 |
| LED | 青色ポンプ + 蛍光体 | 450 nm 付近の狭いポンプ + 広い蛍光体 | 非対称な蛍光体バンド 1 本で近似可。PWM は色度不変。ストークス損失 18.9% | 03, 06 |
| ネオン | ガス放電 (Ne の輝線) | 橙赤の輝線 (主波長 616 nm) | 無限長ランバート円柱は線光源 E = πLR/d に厳密一致。点光源は不可。色は Ne 輝線の Boltzmann モデルから | 04, 05, 06 |

## 省略の分類

| 種類 | 意味 | 検証の要求 | 例 |
|---|---|---|---|
| A 恒等 | 式変形で寄与が 0、または閉形式に等しい | ビット一致、または解析値との一致 | 定数放射率は色度を変えない / PWM は色度不変 / 円柱 = 線光源 |
| B 条件付き | 前提を満たすときだけ省ける。前提の検査自体は省けない | 前提ごとの誤差の上限 | 有限長の管を無限長とみなす (Z/d の条件) |
| C 期待値 | サンプルは変わるが平均は不変 (不偏) | 平均の一致 + 分散とコスト | - |
| D 不可 | 証明できない、または反例がある | 偏り・反例の実測 | XYZ 一致でも物体色がずれる (メタメリズム) |
| E 近似 | 厳密ではない。誤差を測ってコストと比べる | 誤差の分布・最大値 | 3 波長サンプル / 蛍光体 1 バンド / 点光源 |

## 実験

| # | 対象 | 問い | 分類 | 結論 |
|---|---|---|---|---|
| 01 | [白熱灯](experiments/incandescent/01-incandescent-blackbody/note.md) | 定数放射率は色を変えるか。調光で色はどう動くか。3 波長サンプルで足りるか | A + E | 定数 ε は色度を変えない (差 5.55e-17)。調光は T = T0 p^(1/4) で赤くなる。3 波長は色度差 0.0264 で粗い |
| 02 | [蛍光灯](experiments/fluorescent/02-fluorescent-metamerism/note.md) | XYZ を一致させた蛍光灯と黒体で物体色は同じか | D | 同じ XYZ (差 5.55e-17) でも平均 ΔE*ab 18.6、最大 31.6 ずれる (メタメリズム) |
| 03 | [LED](experiments/led/03-led-phosphor-pwm/note.md) | 2 成分モデル・PWM 調光・波長シフト・ストークス損失 | E + A | 非対称バンド 1 本で RMS 2.6% (対称は 12.6%)。PWM は色度不変 (0)。+5 nm シフトで色度差 0.0056。損失 18.9% |
| 04 | [ネオン](experiments/neon/04-neon-tube-line-light/note.md) | 円柱面光源は線光源・点光源で表せるか | A + B | 無限長ランバート円柱は E = πLR/d に厳密一致 (差 1.54e-14)。点光源は d/R = 10 で 95% 誤差。有限長は Z/d ≥ 1.69 で 5% 以内 |
| 05 | [ネオン輝線](experiments/neon/05-neon-line-spectrum/note.md) | Ne I の輝線から色度と線形 RGB を出せるか | B + D | Boltzmann 重み (kT_exc = 0.2 eV) で (0.6859, 0.3140)、主波長 616 nm の橙赤。kT_exc 0.05–1 eV で主波長 607–624 nm。sRGB の外 (G = −0.24) で、白を加える写像で (4.6606, 0, 0.1275)。NIST 相対強度の直接和は白っぽい桃色で不可 |
| 06 | [ランプ寸法と全光束](experiments/emission/06-lamp-geometry-flux/note.md) | 現実的な寸法と面輝度から全光束 Φ = π A L を出すと定格と合うか。タングステンの ε(λ) は色・輝度を変えるか | A + B | Φ = π A L は凸ランバート面で厳密 (数値差 1.41e-15)。T8 3274 lm (定格 3350, −2.3%)、LED 3280 lm (3240, +1.2%)、ネオン 148 lm/m。タングステン ε(λ) で色度差 0.00637、輝度 0.432 倍。実 60 W ワイヤは 2620 K で 870 lm、CG コイルは 2.32e6 cd/m² |
| 07 | [ハロゲンランプ](experiments/incandescent/07-halogen-lamp/note.md) | 3000 K・石英バルブで色度・全光束・効率はどう変わるか。石英の透過窓から壁温度の条件はどう決まるか | A + B + E | 2856→3000 K で色温度 +155 K、Y_w × 1.52、K × 1.22。石英の 2 面透過率 0.933 (ソーダ石灰 0.918、06 の 0.85 より +9.7%)。806 lm のワイヤ面積は 35.33 → 21.13 mm² (0.60 倍)、L_coil は同じ 2.32e6 cd/m²。3000 K の放射は 83.4% が石英の窓 (0.2–2.5 µm) を通る |

## 旧方針の実験 (アーカイブ)

- [experiments/archive/01-zero-skip](experiments/archive/01-zero-skip/note.md):
  行列ベクトル積のゼロ寄与項スキップ (分類 A)。発光モデルとは無関係なのでアーカイブした。

## 実験の置き場所と形式

- `experiments/<分野>/<番号-タイトル>/` に `note.md` と `check.py` を置く
  (例: `experiments/led/03-led-phosphor-pwm/`)。
  分野で名前空間を切るので、番号が分野をまたいでぶつかってもよい。
- `note.md` は **問い → 前提 → 証明 → 数値検証 → 省略の効果 → 限界・次の問い** の順。
  失敗した実験は「失敗の記録」節を足す。
- `check.py` は numpy のみで単体動作し、主張を assert で確かめ、根拠になった表を出力する。
  乱数は seed を固定する。
- 新しい実験は README.md の表に分類 (A〜E) と結論を 1 行で追記する。
- 仮説・結果・次の問いは [JOURNAL.md](JOURNAL.md) (思考ログ) に追記する。

## 進め方

詳しくは [AGENTS.md](AGENTS.md)。1 ターン = 1 主題 + 思考ログ。
未着手の発光体と次の問いは [BACKLOG.md](BACKLOG.md)。
実験の前後に、問い・仮説・結果・次の問いを JOURNAL.md に残す。

## 実行

各 `check.py` は単体で動く (numpy のみ)。

```
python experiments/incandescent/01-incandescent-blackbody/check.py
python experiments/fluorescent/02-fluorescent-metamerism/check.py
python experiments/led/03-led-phosphor-pwm/check.py
python experiments/neon/04-neon-tube-line-light/check.py
python experiments/neon/05-neon-line-spectrum/check.py
python experiments/emission/06-lamp-geometry-flux/check.py
python experiments/incandescent/07-halogen-lamp/check.py
```
