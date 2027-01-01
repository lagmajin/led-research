# physical-lighting-research — 3DCG のための物理照明シミュレーション

実在する光源の仕様や測定値から、**光源自体がどう見えるか**と、
**その光が周囲をどう照らすか**を再現するための研究です。

たとえば、白い壁を同じ明るさ・同じ色に照らす二つの照明でも、赤い布の色は
違って見えることがあります。布に届く光の分光分布と布の分光反射率を
組み合わせて、どの条件で差が生じるかを調べます。

## 研究範囲

以下は今後取り組む対象も含みます。検証済みの条件と結論は[実験一覧](#実験)にまとめています。

| 研究対象 | 問い |
|---|---|
| 自然光（太陽、天空、月、炎、雷） | 時刻や大気の状態、発光の時間変化が影や色にどう影響するか |
| 人工光（LED、熱放射、放電、レーザー、化学発光） | 発光機構からスペクトルと出力をどう予測するか |
| 照明器具（反射板、レンズ、拡散板） | IES 配光データと発光面の形状から、どの距離まで照度を再現できるか |
| 光の伝搬と反射 | 遮蔽、散乱、相互反射で被写体に届く光がどう変わるか |
| 測色と撮像 | 分光反射率、調光波形、露光時間が物体色やちらつきにどう現れるか |
| レンダリング | 許容誤差の範囲で波長・空間・時間の計算をどこまで省けるか |

## 検証方法

まず、観測する量を決めます。器具を直接見るなら発光面の輝度（cd/m²）、
机の明るさを調べるなら机上面の照度（lx）が一例です。
次に、物理モデルから観測量を導き、CG で使う近似と比較します。
**数学的証明と数値検証**を組み合わせ、厳密に省ける項と、条件によって誤差が出る項を区別します。

## 発光体ごとの基礎理論と CG モデル

| 発光体 | 物理 | 分光の特徴 | CG モデルの要点 | 実験 |
|---|---|---|---|---|
| 白熱灯・ハロゲン | 熱放射 (黒体・灰色体)、εσT⁴。ハロゲンは石英バルブ + ハロゲンサイクルで 3000 K | 連続スペクトル、可視域は約 10–13% | 放射率は色度から消える。調光は T = T0 p^(1/4) で赤くなる。ハロゲンは同じ光束・コイルで輝度は同じ、色だけ 3000 K になりワイヤ面積は 0.60 倍 | 01, 06, 07 |
| 蛍光灯 | 水銀放電 + 蛍光体 | 輝線 + 広帯域 3 バンド | 3 値 (XYZ/RGB) では演色性が決まらない (メタメリズム)。丸形は Pappus で面積 πD_mean·πd、曲げても Φ=πAL。コンパクトは D 50 mm で L 3.3e4 cd/m² | 02, 06, 10 |
| LED | 青色ポンプ + 蛍光体 | 450 nm 付近の狭いポンプ + 広い蛍光体 | 非対称な蛍光体バンド 1 本で近似可。PWM は色度不変。ストークス損失 18.9%。形態で L は 2.9e3 (パネル)〜4e4 (テープ) cd/m² と約 14 倍 | 03, 06, 11 |
| ネオン | ガス放電 (Ne の輝線) | 橙赤の輝線 (主波長 616 nm) | 無限長ランバート円柱は線光源 E = πLR/d に厳密一致。点光源は不可。色は Ne 輝線の Boltzmann モデルから | 04, 05, 06 |
| 水銀灯 | 高圧水銀放電の輝線 + 蛍光体 (赤) | 404.7/435.8/546.1/578.0 nm + 619 nm の広帯域 | 透明は青緑白 (0.295, 0.386)、蛍光体の変換率で 6900→4000 K。蒸気圧が上がるまで暗い (80% まで 4 分) | 08 |
| ナトリウム灯 | Na の D 線 589.0/589.6 nm。高圧は広がり + 自己吸収 | 低圧は単色 (主波長 589.2 nm)。高圧は D 帯の幅でわずかに動く | 低圧は色相が消え ΔE*ab 平均 84.8。単色の K は 527.6 lm/W_rad (限界 520)。HPS は幅 σ 0.5–8 nm・自己吸収 d 0–0.9 でも色度差 0.0069 | 09 |
| メタルハライド灯 | 水銀放電 + 金属ハライド (In・Tl・Na・Dy) の輝線 | 水銀 4 線 + 添加物の線 (451/535/589/626 nm) | In・Tl で青緑を白へ。Na と添加物合計 a で 4500 K。赤 Dy 625.9 nm で ΔE*ab 32.9→24.4 (Ra 61→85 と同じ向き) | 12 |
| キセノン灯 | 高圧 Xe 放電 (連続成分は 6200 K 黒体に近い) + フラッシュの RLC パルス | 可視はほぼ連続。Xe 線は近赤外 (823, 882 nm) が主 | 可視の色は黒体のまま、近赤外線は色度に効かない (差 1e-9)。可視線を足すと 6202→9159 K。フラッシュ FWHM 0.198 ms、輝度 1e8 cd/m² | 13 |
| ガス灯・ガスマントル | 選択放射体 (可視 ε 高・赤外 ε 低) の熱放射 + 炎の化学発光 | 連続 (黒体と同じ色度) | 可視の ε は色度を変えない (A、端で 1e-6)。K_rad 3.81 倍 (2000 K)、2.2 lm/W は燃焼熱の 36% が放射。マントルは炎の 4.75 倍 | 14 |
| ろうそく | すすの熱放射 (黒体) | 連続 + ガスのバンド | 色 (0.55, 0.41) = 黒体 1766 K。1 cd・12.57 lm、炎 5 cm² で 8000 cd/m²、0.157 lm/W。1/f ゆらぎ (指数 −1.02、変調 12%、半値幅 0.29 s) | 15 |
| 有機 EL (OLED) | 有機分子の広い 3 バンド (460/540/615 nm) | 広いガウス 3 本で 3000 K (ΔE*ab 3.1) | 混合比 0.13 : 0.37 : 0.50 で 3000 K、K_rad 350.9 lm/W_rad。燐光は蛍光の 4 倍。実測 7 枚で Φ=πAL の差 ≤17.2%、輝度 2500–9000 cd/m² | 16 |
| アーク灯 | 炭素電極間のアーク。陽極クレーターは黒体 3800 K + CN/C2 バンド | 3800 K 黒体に CN 388/422 nm と C2 474/517/564 nm が重なる | クレーター 3800 K で輝度 1.81e8 cd/m² (探照灯実測の 1.3–1.5 倍)、CCT 3817 K。C2 10% で y +0.018。低輝度アーク Φ 2000–4000 lm → クレーター径 2.1–3.0 mm。高輝度 1200 cd/mm² で 3.58e5 lm | 17 |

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
| 214 | [LEDの物体色](experiments/led/214-object-colour/note.md) | 赤バンド追加で全色改善するか | E + D | 平均ΔE00はLuxeonで1.07921→0.56590、YAGで0.12261→0.12473 |
| 213 | [天空の遮蔽](experiments/radiometry/213-sky-horizon/note.md) | 同じ立体角なら照度損失も同じか | A + D | 等輝度天空の半分を水平線から隠すと水平面照度損失は25〜50% |
| 01 | [白熱灯](experiments/incandescent/01-incandescent-blackbody/note.md) | 定数放射率は色を変えるか。調光で色はどう動くか。3 波長サンプルで足りるか | A + E | 定数 ε は色度を変えない (差 5.55e-17)。調光は T = T0 p^(1/4) で赤くなる。3 波長は色度差 0.0264 で粗い |
| 02 | [蛍光灯](experiments/fluorescent/02-fluorescent-metamerism/note.md) | XYZ を一致させた蛍光灯と黒体で物体色は同じか | D | 同じ XYZ (差 5.55e-17) でも平均 ΔE*ab 18.6、最大 31.6 ずれる (メタメリズム) |
| 03 | [LED](experiments/led/03-led-phosphor-pwm/note.md) | 2 成分モデル・PWM 調光・波長シフト・ストークス損失 | E + A | 非対称バンド 1 本で RMS 2.6% (対称は 12.6%)。PWM は色度不変 (0)。+5 nm シフトで色度差 0.0056。損失 18.9% |
| 04 | [ネオン](experiments/neon/04-neon-tube-line-light/note.md) | 円柱面光源は線光源・点光源で表せるか | A + B | 無限長ランバート円柱は E = πLR/d に厳密一致 (差 1.54e-14)。点光源は d/R = 10 で 95% 誤差。有限長は Z/d ≥ 1.69 で 5% 以内 |
| 05 | [ネオン輝線](experiments/neon/05-neon-line-spectrum/note.md) | Ne I の輝線から色度と線形 RGB を出せるか | B + D | Boltzmann 重み (kT_exc = 0.2 eV) で (0.6859, 0.3140)、主波長 616 nm の橙赤。kT_exc 0.05–1 eV で主波長 607–624 nm。sRGB の外 (G = −0.24) で、白を加える写像で (4.6606, 0, 0.1275)。NIST 相対強度の直接和は白っぽい桃色で不可 |
| 06 | [ランプ寸法と全光束](experiments/emission/06-lamp-geometry-flux/note.md) | 現実的な寸法と面輝度から全光束 Φ = π A L を出すと定格と合うか。タングステンの ε(λ) は色・輝度を変えるか | A + B | Φ = π A L は凸ランバート面で厳密 (数値差 1.41e-15)。T8 3274 lm (定格 3350, −2.3%)、LED 3280 lm (3240, +1.2%)、ネオン 148 lm/m。タングステン ε(λ) で色度差 0.00637、輝度 0.432 倍。実 60 W ワイヤは 2620 K で 870 lm、CG コイルは 2.32e6 cd/m² |
| 07 | [ハロゲンランプ](experiments/incandescent/07-halogen-lamp/note.md) | 3000 K・石英バルブで色度・全光束・効率はどう変わるか。石英の透過窓から壁温度の条件はどう決まるか | A + B + E | 2856→3000 K で色温度 +155 K、Y_w × 1.52、K × 1.22。石英の 2 面透過率 0.933 (ソーダ石灰 0.918、06 の 0.85 より +9.7%)。806 lm のワイヤ面積は 35.33 → 21.13 mm² (0.60 倍)、L_coil は同じ 2.32e6 cd/m²。3000 K の放射は 83.4% が石英の窓 (0.2–2.5 µm) を通る |
| 08 | [水銀灯](experiments/discharge/08-mercury-lamp/note.md) | 高圧水銀放電の輝線 + 蛍光体で色度・色温度はどうなるか。蒸気圧から立ち上がりの条件は | B + E | 透明 (0.2947, 0.3856, 参考 6924 K)。蛍光体 (YVO4:Eu 619 nm) の変換率 η_uv 0→1.2 で 6924→4017 K (η_uv=0.5 で 5252 K)。404.7 の自己吸収で色度差 0.0076。水銀の動作圧力 2–15 気圧は 671–828 K、常温 300 K は 0.31 Pa (1.5e-6 倍) |
| 09 | [ナトリウム灯](experiments/discharge/09-sodium-lamp/note.md) | 低圧 Na の単色光で色度・物体色・効率はどうなるか。高圧 Na の広がりと自己吸収で色は変わるか | A + D + E | 低圧 Na (589.0:589.6 = 2:1): (0.5678, 0.4321)、主波長 589.2 nm、K = 527.6 lm/W_rad (限界 520、実ランプ 180 は 34%)。8 パッチの色度が重なり ΔE*ab 平均 84.8 (最大 103.8)。HPS: σ 0.5–8 nm・d 0–0.9 で色度差 0.0069、CCT 1858–1890 K、K −0.9% |
| 10 | [蛍光灯の形態](experiments/fluorescent/10-fluorescent-forms/note.md) | 管を曲げても Φ = π A L は使えるか。直管・丸形・コンパクトで面輝度と効率はどう違うか | A + B + E | 円環の面積は Pappus で πD_mean·πd = 0.05610 m² (平均径 2 通りが一致)。T8 11254 cd/m²、丸形 30 (2050 lm) 11632 (+3.4%)。コンパクト 810 lm: D 50 mm 32828、A 60 mm 22797、G15 90 mm 10132 cd/m² (面積比 3.24 倍)。D 50 の蛍光灯は電球型 LED より L 1.44 倍、効率は LED が 1.67 倍 |
| 11 | [LED の形態](experiments/led/11-led-forms/note.md) | 電球型・シーリング・街灯・テープで平均面輝度と効率はどう違うか。面積の仮定は何か | A + B + E | L は 2.86e3 (パネル)〜3.98e4 cd/m² (テープ 1000 lm/m) で約 14 倍。シーリング 5.4–7.4e3、街灯 1.02e4、電球型 2.28e4、テープ 1.1–4.0e4。効率 97–134 lm/W (赤テープ 35)。πAL の逆算差 1.40e-16。面積の仮定が 2 倍で L も 2 倍 |
| 12 | [メタルハライド灯](experiments/discharge/12-metal-halide-lamp/note.md) | 水銀の輝線に In・Tl・Na を混ぜると色はどう変わるか。赤 Dy 625.9 nm で ΔE*ab は減るか | B + E | 水銀のみ (0.2947, 0.3856) に 3 線を足すと白へ。In:Tl:Na = 0.17:0.17:0.65、a = 3.85 で (0.3641, 0.3847)、4499 K、ΔE*ab 32.9。Dy 626 nm を r_dy 0→0.6 で 4499→3096 K、ΔE*ab 32.9→24.4 (単調減)。公表値 3 線 Ra 61–68 / Dy 入り Ra 85–86 と同じ向き |
| 13 | [キセノン灯](experiments/discharge/13-xenon-lamp/note.md) | 6200 K 黒体 + Xe 線で色度はどうなるか。フラッシュの RLC パルスとアークの点光源判定 | A + B + E | 6200 K 黒体 (0.3184, 0.3285)。可視線 f 0→0.3 で 6202→9159 K、近赤外線 823/882 nm の XYZ 相対差 1.03e-9 (色度不変)。フラッシュ (C 300 µF、L 50 µH、R 0.5 Ω、V0 1000 V): E 150 J、i_pk 1209 A、FWHM 0.198 ms。アーク L = 1.00–2.30e8 cd/m²、Φ 942–5781 lm、50 m で 3.9e-5 rad |
| 14 | [ガス灯・ガスマントル](experiments/discharge/14-gas-mantle-lamp/note.md) | 選択放射体の色度は黒体のままか。K_rad と 2.2 lm/W の内訳は | A + B + E | 可視 ε_vis 0.4–0.8 で色度差 ≤1e-6 (黒体 2000 K (0.5242, 0.4157))。ε_vis 0.6・ε_ir 0.15 で K_rad は黒体の 3.81 倍 (6.1 lm/W_rad、2000 K)、2.2 lm/W は燃焼熱の 36% が放射。2800 K で CCT 2825 K。マントルは開放炎の 4.75 倍 |
| 15 | [ろうそく](experiments/combustion/15-candle-flame/note.md) | 炎の色は何 K の黒体か。輝度・効率は合うか。1/f ゆらぎを再現できるか | E + C | 色 (0.55, 0.41) = 黒体 1766 K (xy (0.5501, 0.4101)、McCamy 1846 K、K_rad 0.52 lm/W_rad)。1 cd = 12.57 lm、炎 5 cm² で 8000 cd/m² (実測 7750–15500)、0.157 lm/W。1/f (seed 42): 変調 RMS 0.120、指数 −1.024、半値幅 0.29 s |
| 16 | [有機 EL (OLED)](experiments/oled/16-oled-panel/note.md) | 3 バンドのガウスで 3000 K の白を作れるか。蛍光と燐光の効率差は。パネルで Φ = πAL は合うか | A + B + E | w = 0.13 : 0.37 : 0.50 で 3000 K (xy (0.4354, 0.4010)、色度差 0.0041)、K_rad 350.9 lm/W_rad、ΔE*ab 平均 3.1。燐光 / 蛍光 = 4.0。実測 7 枚で Φ=πAL の差 ≤17.2%、輝度 2536–8976 cd/m²、効率 30–72 lm/W |
| 17 | [アーク灯](experiments/discharge/17-arc-lamp/note.md) | 炭素アークのクレーター黒体・CN/C2 バンド・輝度と全光束 | A + B + E | 3800 K 黒体 (0.3891, 0.3828)、CCT 3817 K、輝度 1.81e8 cd/m² = 116,539 cd/in² (探照灯実測 8–9e4 の 1.29–1.46 倍)。CN 10% で 3817→3955 K、C2 10% で y 0.3828→0.4010・4462 K。低輝度アーク (2000–4000 lm) のクレーター径 2.1–3.0 mm。高輝度 (1200 cd/mm²、径 11 mm) で Φ 3.58e5 lm |
| 18 | [ネオンの自己吸収と折れ管](experiments/neon/18-neon-self-absorption-shape/note.md) | 自己吸収 (下準位の密度差) でネオンの色はどう動くか。折れ管の配光は直管とどう違うか | A + B + E | 薄いネオン 26 線 (0.6860, 0.3140)、主波長 616 nm。κ 0→4 で 640.2 nm は 0.245 倍、585.2 nm は 0.993 倍、xy → (0.6756, 0.3244)。直管と L 字管 (Φ 188.5 lm、h 2 m): 最大相対差 7.4%、h 0.5 m で 58% |
| 19 | [Ar-Hg 混合放電と文字形状](experiments/neon/19-neon-arg-hg-shape/note.md) | 蛍光体なしの低圧 Hg 放電の色は 6000 K になるか。Ar を混ぜると色は動くか。Z 字管の配光は直管とどう違うか | A + B + E | 低圧 Hg (A_ki 比 0.42:1.14:1.00、黄色重み w_y 1.33) で CCT 5996 K、xy (0.3203, 0.3582)、K_rad 383 lm/W_rad。Ar だけは薄紫 (0.2671, 0.1033)。Ar を 3 倍まで混ぜても |Δxy| ≤ 0.0105。Z 字管 (管長 2.17 m、Φ 1603 lm) の水平面配光 max/min 1.80、横の直管は ∞、縦の直管は 1 |
| 20 | [3D 直接光シミュレータ](experiments/simulation/20-direct-light-3d/note.md) | 任意 3D 位置・向きの光源/受面を汎用面積積分できるか。線光源恒等・Φ=πAL・受面余弦則・点光源の近接場崩れ | A + B + E | 円柱の汎用 3D 積分は有限解析積分に 8.8e-5・線光源 πLR/d に有限長 0.479% 差 (Z/d=2.5)、回転不変 1.4e-16、余弦則 E(β)=E0cosβ (≤45°, 5e-5)。矩形パネル遠方 E=LA/d²・Φ 回復 3231/3235 lm、等方点と軸上 4 倍、近接で πL 飽和・点近似 72 倍過大。T8 3350・パネル 3235・電球 806 lm の部屋で重ね合わせ誤差 0・調光 0.300・逆二乗+余弦を確認 |
| 21 | [遮蔽・影](experiments/simulation/21-occlusion-shadows/note.md) | 3D シミュレータに遮蔽物・影を追加し、硬い影の半径と面光源の半影を検証 | A + B + E | 点光源+球の硬い影: 影の縁 0.4025 m が相似の R_sh=0.4036 m (近似 0.4000) と一致、中心 E=0・外で逆二乗則 1e-8。面光源は小 (0.24m) でアンブラ 0.20・ペナンブラ 0.23 m、大 (1.10m) でアンブラ 0・中心可視率 0.749・ペナンブラ 0.70 m。光源拡大でアンブラ消滅・半影拡大 |
| 22 | [熱時定数と調光リップル](experiments/incandescent/22-thermal-dimming/note.md) | フィラメントの熱時定数と PWM/交流変調の温度リップル。高周波 PWM と低周波・ちらつきの違い | A + B + E | 平衡 T0 誤差 0、線形化ステップ/正弦波が解析解に 2.2e-9/2.7e-10 K で一致 (τ=0.1s, C=0.0086 J/K)。低域通過: ΔT は 0.5Hz 66.8K→50Hz 2.23K→5kHz 0.022K、高周波 1/f 則 (比 10.00)。全非線形 T⁴ で 0.5Hz pp134K・50Hz pp4.5K (比 30)、平均 T≈T0。高周波 PWM は T 一定で色度不変 (03)、低周波/位相制御はちらつきと色変化 |
| 23 | [3D 時間シミュレーション](experiments/simulation/23-time-flicker-3d/note.md) | 3D 床面照度に PWM 調光と熱ちらつきを時間軸で接続。平均・色度不変・低/高周波リップル | A + B + E | 理想 PWM (d=0.3) の平均照度=dE0・色度比差 2.2e-16 (03 不変を空間で)。熱変調 δP=0.1P0: 0.5Hz は m 0.905-1.096・ちらつき pp19%・中央床 115-138 lux、50Hz は pp0.6%・比 30 倍。平均 m=1.0000 で時間平均照度は E0 に回帰 |
| 24 | [相互反射 GI](experiments/simulation/24-interreflection-gi/note.md) | 1 バウンス拡散反射で影を持ち上げ色滲みを再現。バウンス視野率の解析検証 | A + B + E | バウンス円盤 F=R²/(R²+h²) が数値と 1e-15 で一致、E_b=ρE_dF・F→1 で ρE_d。色付き ρ=(.8,.3,.2) の RGB 比が ρ と一致する色滲み。21 の黒い影 (直接 0) に天井 1 バウンス 28.8 lux (ρE_dcFc) が fill |
| 25 | [複数バウンス GI](experiments/simulation/25-radiosity-multibounce/note.md) | 閉空間の相互反射を幾何級数・反復・ラジオシティ求解で検証 | A + B | 2 面 F=1 で E_tot=E_d/(1-ρ_fρ_c)、ρ=.8 で 2.78 倍・277.8 lux。部分和/反復 (k=73)/2x2 解が 1e-9 以内で一致。1 バウンス 164 < 無限 278。ρ=.3 で 1.10 倍、ρ=.9 で 5.26 倍と反射率で単調増加 |
| 26 | [3D レンダリング](experiments/simulation/26-render-3d/note.md) | 統合した照明モデルを画像化し、照度・色・影を PPM 出力で確認 | E + A | 20/21 コアを統合し 64×64 PPM 生成。影シーンは中心 E=0・外 10.4 lux・画素 暗26/明230、部屋は最大178 lux・パネル下 (161,169,176) 冷色・電球下 (79,69,59) 暖色。PPM は生成アーティファクトで非コミット |
| 27 | [MC 照明](experiments/simulation/27-monte-carlo-lighting/note.md) | 面光源サンプリング+shadow ray の不偏性・分散コスト・半影 (C 期待値) | C + E | 円盤 F=0.5 解析 40 lux に N=4096 平均 39.99 (0.03%)、RMSE は 1/√N (slope -0.49, 比 7.0)、RMSE√N 一定。球遮蔽で可視率 0.742 の部分影 (半影)、影 E 8.00→5.77 lux |
| 28 | [商用・位相調光ちらつき](experiments/incandescent/28-mains-flicker/note.md) | 商用 AC 100Hz と位相制御ダイマーの温度/光束リップル・FI | B + E | 50Hz/100Hz は τ=.1 で T pp22.3K・光束 3.18%・FI.005 (τ .05/.2 で 44.5/11.1K)。位相 α=0/45/90/135° で平均電力 1.00/.91/.51/.09・光束 1.00/.91/.50/.10 と単調減。FI は深調光で単調増せず実測値を報告 |
| 29 | [重要度サンプリング](experiments/simulation/29-importance-sampling/note.md) | MC 面光源の寄与密度 pdf 逆関数サンプルで分散低減・理想重み | A + C/E | 同軸円盤で重要度重みが定数 40 (幅 7e-15) の零分散。一様 MC は平均39.97・RMSE0.462、重要度は SD/RMSE 数値誤差級で不偏。NEE/MIS/パストレーシングの理想限界 |
| 30 | [バウンス遮蔽と GI fill](experiments/simulation/30-bounce-visibility/note.md) | 24 の 1 バウンス GI にバウンスレイ遮蔽を入れると影の fill はどう変わり、遮蔽なし近似はいつ壊れるか | A + C + B/E | 球シルエット視野率 F_block=a²/d²=.0178 で天井 fill 28.8→27.38 lux (GL+V 27.36・MC 27.35、RMSE 1/√N slope -.50)。a=.1/.2/.4/.8 で遮蔽なし 28.8 が 1.01/1.05/1.25/4.76× 過大、a/d→.6 で破綻 |
| 31 | [円環蛍光灯の形状係数](experiments/fluorescent/31-ring-view-factor/note.md) | 丸形蛍光灯 (円環トーラス) の軸上照度・遠方異方性・直管近似の条件 | A + B/E | 軸上 E=4πLrRh/(R²+h²)^1.5 に閉じ GL と 2.8e-16。遠方 E h²→I_axis=4πRrL・異方性 4/π=1.273 (軸上 +27%)。直管則 πLr/d は近接 h/R≲.24 で 5%、横ずれは余弦 h/d_perp 補正、内側ループは回り込みで破れる |
| 32 | [複数バウンス MC と RR](experiments/simulation/32-path-trace-rr/note.md) | パストレーシングの複数バウンスで有限打ち切りのバイアスとロシアンルーレットの不偏性は | A + C + B/E | 閉 F=1 で E_inf=277.8 に対し K=3/10 打ち切りは 16.8%/0.74% 低バイアス (tail E_d q^(K+1)/(1-q))。RR (p=q) MC は平均 278.3・RMSE 1/√N (slope -.47)・パス長 2.78 で不偏、p=.5/.64/.9 で分散-パス長トレードオフ |
| 33 | [LED 配光曲線](experiments/led/33-led-beam-distribution/note.md) | cosine-power ビームの光束・FWHM・製品クラスの遠方照度 | A + B/E | Φ=2πI0/(m+1)・FWHM θ=acos(2^-1/m) を GL/二分法で検証 (3.4e-15)。同じ 806 lm でも等方電球 64.1 cd に対し m=1/4/8 は 4/10/18 倍の軸上光度、ビーム 120/65.5/47.0° (遠方 E=I/d² は B/E) |
| 34 | [MC GI 統合レンダラ](experiments/simulation/34-gi-render/note.md) | 26 の直接光レンダラに 30/32 の GI を入れると黒い影はバウンスで持ち上がるか | E + A/C | 128²・N=64 MC 天井バウンスで影中心 0→25.8、影外 10.5→37.8、GI 平均 21.1 lux。左 GI なし/右 GI あり PNG。球のバウンス遮蔽で影はわずかに暗く残り、ノイズは 1/√N (32) |

| 38 | [LED PWM と接合温度](experiments/led/38-led-pwm-thermal/note.md) | 平均発熱で接合温度の時間変動を省けるか | A + E | 一次熱回路の周期平均は 6 K、0.5/100/1000 Hz のリップルは 19.9504/0.4199/0.0420 K。発光色は未検証 |
| 02 | [発光円柱の自己吸収](experiments/neon/02-neon-optical-depth/note.md) | 円柱の弦長を無視した一様輝度の誤差は | B + E | 中心光学深さ 1 で中心輝度の一様化は横積分を 18.920% 過大評価 |

| 39 | [蛍光体の残光](experiments/fluorescent/39-phosphor-afterglow/note.md) | 一次残光は周期励起の平均と瞬時波形をどう変えるか | A + E | 仮定 τ=0.01 s、d=0.25 で平均 0.150000 W は不変、1→1000 Hz の相対リップルは 4.000000→0.074988 |
| 40 | [LED 接合温度と発光色](experiments/led/40-junction-color/note.md) | 接合温度と PWM は発光色・明るさをどう変えるか | A + B + E | 仮定モデルで 25→85 °C の Y 比 0.906718、Δu′v′ 0.001715。0.5 Hz PWM では 31 °C 固定比 Y −1.726192% |

| 41 | [フィラメントの温度依存抵抗](experiments/incandescent/41-filament-resistance/note.md) | 抵抗の温度依存が調光時の熱平衡をどう変えるか | B + E | 仮定モデルで電圧半分の Y は抵抗連成 0.064926、固定抵抗 0.024774、固定抵抗誤差 −61.842% |
| 42 | [LED 実測と二温度](experiments/led/42-measured-two-temperature/note.md) | 実測光束とモデルの差、接合・蛍光体温度の差は | D + B + E | 放熱板 80 °C で予測 101.549 lm・観測 98 lm。別研究の等温仮定は蛍光体温度を 15.9〜25.5 K 過大評価 |

| 43 | [放電の衝突消光](experiments/discharge/43-discharge-lifetime/note.md) | 圧力に伴う非放射失活は放射分岐比をどれだけ変えるか | B + E | 仮定例で 0.5 bar の放射分岐比 0.508717、消光を無視すると光子率 96.57% 過大 |
| 44 | [LED 同一個体の二温度検証](experiments/led/44-matched-junction-test/note.md) | 接合温度を揃えた DC とパルスの実測放射束差を二温度モデルで説明できるか | D + B + E | 同一 LED の実測差 +4.1/+4.2%。モデルは +4.1% に適合できるが、蛍光体温度差は単独で特定できない |

| 45 | [輝線の有限波長窓](experiments/neon/45-line-pressure/note.md) | 圧力で広がる輝線をデルタ線にすると窓内光量はどうずれるか | A + E | 仮定した半値半幅 0.1 nm・窓半幅 0.2 nm ではローレンツ窓内割合 0.70483276、デルタ線は 41.878% 過大 |

| 46 | [OLED の角度依存スペクトル](experiments/oled/46-angle-cosine/note.md) | 半球の分光積分が同じでも方向による色と光束は変わるか | A + E | 仮定 2 バンドで 60° の xy 距離 0.042831、正面基準ランバートの光束は 0.919486 倍 |

| 47 | [蛍光体の再吸収](experiments/fluorescent/47-phosphor-reabsorption/note.md) | 再吸収と失活を省くと光子脱出率はどうずれるか | A + E | 仮定 r=0.6・再放射効率 0.8 の脱出率 0.769231、省略誤差 +30.000% |
| 48 | [公開された LED の色度と光束](experiments/led/48-published-color-check/note.md) | 温度別の分光モデルと同一 LED の実測色・光束は合うか | A + E | 340 K の実測 90.1 lm 対著者モデル 89.5 lm、Δu′v′ 0.003257。蛍光体温度は未確認 |

| 49 | [炎の有限光学深さ](experiments/combustion/49-flame-optical-depth/note.md) | 波長依存の吸収を薄い炎・灰色で近似すると輝度と色はどうずれるか | B + E | 仮定 τ550=1 で薄近似の Y は 1.545549 倍、同 Y の灰色体との xy 距離 0.009105 |

| 50 | [近接輝線と分光分解能](experiments/discharge/50-line-blending/note.md) | 二輝線の分離は器械関数でどう変わるか | A + B + E | 等強度・間隔 0.6 nm なら二極大の臨界 FWHM 0.706446 nm。0.70 nm では谷がピークの 0.999749 倍 |

| 51 | [LED の波長別熱変化](experiments/led/51-spectral-thermal-bands/note.md) | 二温度の波長別変化を灰色・単一温度にまとめられるか | A + E | 仮定例 Tj=100 °C、Tp=66.25 °C: Tp=Tj で Y −5.7971%、灰色補正で Δu′v′ 0.004110。実測未検証 |
| 51 | [蛍光灯の輝線比](experiments/fluorescent/51-line-ratio-color/note.md) | 放射束一定で輝線配分を変えると色度・光束は変わるか | A + E | 仮定例 1 W 固定で 546 nm 線配分 25→75%: 422.110893→428.468473 lm |

| 52 | [蛍光灯の温度別実測 SPD](experiments/fluorescent/52-measured-temperature-spd/note.md) | 温度別分光照度の少数条件から未使用温度の色度・照度を予測できるか | A + E | 4 本の蛍光管の実測: 5/20/35 °C で作った分光補間の未使用 5 条件最大誤差は照度 5.769%、Δu′v′ 0.000629 |
| 52 | [白熱体の帯域配分](experiments/incandescent/52-temperature-band-allocation/note.md) | 調光時に全帯域を一律に暗くできるか | A + E | 仮定黒体 2400 K で灰色近似の帯域最大誤差 116.4190%。3 温度表の対数補間は 2550 K で最大 4.069511% |

| 56 | [分光格子と標本数](experiments/simulation/56-spectral-convergence/note.md) | 実測格子・1 nm・10 nm と 48/128/512 標本はどう違うか | A + C + E | 共通 512 光路の XYZ ノルム差は 1 nm で 0.00084326、10 nm で 0.07927140 |
| 56 | [二輝線の分光格子](experiments/neon/56-two-line-resolution/note.md) | 狭い 2 線の積分は格子位置でどう変わるか | A + E | 仮定 σ=0.12 nm、間隔 0.6 nm で 1 nm 標本の最大誤差 85.388930% |

| 57 | [公式 CIE と多重反射](experiments/simulation/57-cie-multibounce/note.md) | 公式等色関数・独立標本で反射次数とノイズはどう収束するか | A + C + E | 仮定箱で 4/8 回は 12 回の床平均 Y 比 −8.197825/−0.976041%；独立 1024 標本の Y 差 RMSE 0.00376269 |
| 57 | [輝線の観測窓](experiments/neon/57-spectral-cutoff/note.md) | 長波長窓外の放射束と光束欠落はどの程度違うか | A + E | 仮定 4 輝線で 700 nm までの光束欠落 0.163732% |

| 58 | [実測材質と 24 回反射](experiments/simulation/58-measured-surfaces/note.md) | 実測した床・壁で 13 回以降の色の回り込みはどの程度か | A + C + E | 仮定箱で 12/16/20 回の床平均 Y は 24 回より 0.321850/0.059781/0.009816% 低い |
| 58 | [周波数と波長の密度](experiments/neon/58-line-bin-integral/note.md) | 輝線の波長変換でヤコビアンを省くと帯域の放射束はどう変わるか | A + E | 仮定 σν/ν₀=0.05 の長波長側割合は 0.500000、ヤコビアン省略で 0.539995 |

| 60 | [面光源と視覚グレア](experiments/vision/60-ocular-glare/note.md) | 同じ眼面照度で点光源の近似は面光源の光幕輝度をどれだけ変えるか | A + E | CIE 式の仮定例で中心 2°・半径 1° の点近似は −20.7134% |

| 61 | [有限の発光面と半影](experiments/simulation/61-area-emitter/note.md) | 有限の面で光源本体と部分遮蔽をどう描くか | A + C + E | 仮定面で総量 12.566370614、20 万標本の部分可視率 0.605525 |
| 61 | [瞳孔回折と画素](experiments/vision/61-glare-extended/note.md) | 理想瞳孔の点像は画素中心 1 点で表せるか | A + E | 555 nm・4 mm の暗環半径 0.581767 分角、仮定 60°/1080 で 0.174530 画素 |
| 62 | [実測反射率と GGX 光沢](experiments/simulation/62-ggx-material/note.md) | 仮定した GGX と拡散の混合サンプリングは積分に一致するか | A + C + E | 40 万方向の直接積分 0.56717164、独立混合標本 0.56773428 |

| 62 | [明暗順応と分光感度](experiments/vision/62-eye-effect/note.md) | 同じ明所応答で暗所応答も一致するか | A + D + E | 合成 460 nm と 610 nm の暗所応答比 215.31888534 |
| 63 | [面配光とワニス反射](experiments/simulation/63-profile-ward/note.md) | 面光源の配光と測定にフィットした異方性反射を組み合わせられるか | B + C + E | 合成配光の総量 12.566370614、混合標本は半球積分と一致 |

| 63 | [順応状態の時間刻み](experiments/vision/63-eye-adaptation/note.md) | 仮定した一次順応を刻みに依らず更新できるか | A + D + E | 解析更新は区分一定で合成可能、Euler は90秒刻みで負値 |
| 64 | [実測配光と同一試料の分光 BRDF](experiments/simulation/64-measured-spectral-brdf/note.md) | 実測配光と方向・波長別反射で多重反射を描けるか | C + E | 波長抽選は和に一致、550 nm 最近傍誤差の95百分位 0.0842 sr⁻¹ |

| 64 | [等価光幕とコントラスト](experiments/vision/64-eye-threshold/note.md) | 一様な光幕でコントラストはどう変わるか | A + B + D + E | 背景5・対象5.2で光幕5なら Weber 比は0.04から0.02 |
| 65 | [同一LEDと分光BRDF補間](experiments/simulation/65-same-led-interpolation/note.md) | 同一試験の配光・SPDと角度補間、多重反射の打切りを検証できるか | A + C + E | 550 nm 保留誤差0.026063813→0.016273389、20回は24回比−0.321993% |

| 65 | [眼の縦色収差](experiments/vision/65-eye-effect/note.md) | 波長で焦点が違うと瞳孔径に応じて幾何ぼけはどう変わるか | A + E | 文献の屈折力差と4 mm瞳孔の仮定で角直径25.714345845分角 |
| 66 | [角度外挿・48回反射・GPU FHD](experiments/simulation/66-wide-angle-fhd/note.md) | 測定点保留で広角を評価し深い反射とノイズを抑えられるか | A + C + D + E | 32回は48回より画面平均Yが0.027750%低く、GPU FHDの標本4倍でノイズ推定約半分 |

| 66 | [網膜像の移動と時間積分](experiments/vision/66-eye-effect/note.md) | 仮定した時間窓を少数時刻で評価してよいか | A + B + C + D + E | 矩形窓の反例で解析値0に対し4中点は−1 |
| 67 | [同一試料広角・96回反射とFHD収束](experiments/simulation/67-same-sample-fhd96/note.md) | 同一試料の角度外挿と48回以降・FHD標本を検証できるか | A + B + C + D + E | 96回基準で48回の画面平均差0.000666%、材料表の整合性は未解決 |

| 67 | [標準観測者とメタメリズム](experiments/vision/67-eye-effect/note.md) | 2°で同じXYZの2光源は10°でも一致するか | A + C + D | 合成光源は2°で一致、10°のu′v′距離0.030027793 |
| 68 | [材料表の差・160回反射とFHD](experiments/simulation/68-material-cause-fhd160/note.md) | 表の差の条件と96回以降・標本収束・表示クリップを調べる | A + B + C + D + E | 条件付き下限に75行、96–160回はFHD平均0.00000001479509994322%、露出で上限超過が変化 |
| 69 | [実測オフィスと表示変換](experiments/simulation/69-measured-office-display/note.md) | 実測室を分光描画し表示明部と標本差を調べる | A + D + E | 室内反射率と形状を使用、配光・実写校正は未適用 |
| 70 | [実測配光と窓の昼光](experiments/simulation/70-photometry-daylight/note.md) | 実測配光と窓の透過・光沢を含む室内を描けるか | A + C + E | 面光源に配光を適用、窓と光沢は近似しFHDの標本差を検査 |
| 71 | [方向依存窓透過と実測BRDF](experiments/simulation/71-directional-window-brdf/note.md) | 窓透過・直射・BRDFと実写・照度の条件は揃うか | A + C + D + E | 窓の計算角度表と別試料BRDFを適用、実写・照度の定量比較は未成立 |
| 72 | [実測照度とBRDF初期化](experiments/simulation/72-measured-illuminance/note.md) | 同条件に近い照度比較と法線方向の揺れを調べる | A + C + D + E | 5測定帯を仮定付き比較し、未初期化を隔離修正 |
| 73 | [実測配光と49点照度](experiments/simulation/73-cie171-49/note.md) | 実測配光で49点を再現しBRDF法線残差を説明できるか | A + C + E | 49点全て測定帯内、中点RMSE 8.689603 lx、法線残差は遮蔽域と一致 |
| 74 | [蛍光灯とネオンの分光比較](experiments/simulation/74-lamp-comparison/note.md) | 実測由来の両スペクトルで多重反射の色は変わるか | A + C + D + E | 代用配光のFHDで直接項を除く割合51.470578%・53.761598%、同一試料配光は未確認 |
| 75 | [蛍光灯とネオンの円筒管](experiments/simulation/75-tube-render/note.md) | 有限管形状と同一試料の配光・分光を扱えるか | A + C + E | 仮定の円筒を各16384 sppで描画、同一個体の実測配光は未確認 |
| 76 | [管端・発光むらとHDR](experiments/simulation/76-tube-hdr/note.md) | 有限管のむらを保ち明部を表示できるか | A + C + E | 区間規格化で光束を揃え、線形EXRとSDR圧縮を生成 |
| 77 | [管の画素フィルターとCC0家具](experiments/simulation/77-antialias-assets/note.md) | 管のジャギー・素材の向きとUVを検証できるか | A + C + E | Gaussianの0.5 cycles/px利得0.169286864、UV反転後に元GLBと一致 |
| 104 | [天板と近接ガラス](experiments/simulation/104-close/note.md) | 木部の反射と接写でのノイズ | C + E | 木部の極端な反射を抑え、瓶は512 sppで差分ノイズが推定効果の約半分 |
| 104 | [反射対の統合](experiments/vision/104-glint/note.md) | 一峰なら統合できるか | B + D + E | 仮想眼で一峰でも単一ガウス化の誤差は1.25 mで15.77% |
| 111 | [分光デバッグパス](experiments/simulation/111-spectral-debug/note.md) | 画素の帯域別放射を保存しRGBと照合できるか | A + C + E | 広域帯域の和の相対RMS差6.88069832e-08、灯面の590 nmピークを確認 |
| 128 | [炎の体積放射と芯の遮蔽](experiments/combustion/128-candle-study/note.md)・[実写比較とOLEDの再検証](experiments/combustion/128-candle-study/review.md)・[等倍検証](experiments/combustion/128-candle-study/audit.md) | 分光と配光が合えば形も省けるか | A+B+C+D+E | 芯と431 nm帯を分け、最大輝度誤差1.795%→0.324%。配光を保つ縮小で影幅44.64→6.48 px |
| 129 | [輝線反射と飽和](experiments/discharge/129-line-saturation/note.md) | 飽和を画素積分前に移せるか | A+B+D | 被覆率6.25%で0.59375→0.15625 |
| 130 | [蝋の階調と茶の屈折、銀器](experiments/combustion/130-table-optics/note.md) | 透過距離と表示の影響は分離できるか | A+B+D+E | 蝋の白域1045→0画素。等光学厚みでも始点移動で透過が変わる |
| 130 | [キセノンのパルス裾](experiments/discharge/130-xenon-flash-tail/note.md) | 二つの閃光時間で露光損失は決まるか | A+D+E | 2 msで0.597%と3.395%に分かれる |
| 131 | [紅茶の屈折と重点抽選](experiments/combustion/131-tea-paths/note.md) | 液面のどの経路に時間を配分するか | A+B+C+D+E | 90秒ではP99悪化、局所48秒追加の同時間枠で分割差37.125%減 |
| 131 | [キセノンと露光時間](experiments/discharge/131-xenon-spectral-tail/note.md) | 時刻別照度と全露光SPDで色が決まるか | A+B+D+E | 2基底の時間積分ならXYZを1203→6乗算に圧縮 |
| 132 | [紅茶の界面光路](experiments/combustion/132-tea-events/note.md) | 全反射と屈折の標本配分 | A+B+C+D+E | 局所分光MIS併用で平均分割差42〜46%減、全景には代償 |
| 132 | [キセノンのトリガ](experiments/discharge/132-xenon-trigger/note.md) | 発光時刻を画素間で共有すべきか | A+D+E | 独立抽選はフレームの揺れを過小評価 |
| 133 | [紅茶の輪郭と全反射](experiments/combustion/133-tea-contour/note.md) | 液面内での計算配分 | A+B+C+D+E | 全景同等、液面平均26〜32%減、中央は悪化 |
| 133 | [キセノンの行間共分散](experiments/discharge/133-xenon-row-jitter/note.md) | トリガ時刻の共有 | A+B+D+E | 露光端をまたがなければ1列に圧縮 |
| 134 | [紅茶の分散配分](experiments/combustion/134-tea-variance/note.md) | 中央最低標本数と推定法別の合成 | A+B+C+D+E | 全景同等、中央平均分割差5〜7%減 |
| 134 | [キセノンの2指数減衰](experiments/discharge/134-xenon-two-decays/note.md) | 露光端と共分散の列数 | A+B+D+E | 交差なしでランク2以下、1端をまたぐ例で3 |
| 135 | [紅茶の光路別逆分散合成](experiments/combustion/135-tea-precision/note.md) | 再描画の負担と共分散 | A+B+C+D+E | 4光路再描画は悪化、共通重みで中央平均0.17%減 |
| 135 | [キセノンの時変分光](experiments/discharge/135-xenon-color-jitter/note.md) | 露光端と行×XYZ共分散 | A+B+D+E | 露光端1つの例でランク3→4 |
| 136 | [LEDと仮想測光実験室](experiments/led/136-virtual-photometry/note.md) | 統一された発光体から光束・輝度・照度を検証 | A+B+D+E | 分光329.330 lm、配光328.673 lm、近接照度は一意でない |
| 136 | [キセノン閃光のゲート測光](experiments/discharge/136-xenon-gated-photometry/note.md) | 短い観測から積算照度を復元できるか | A+B+D+E | 既知2時定数と未知背景なら無雑音3ゲートで復元 |
| 137 | [蛍光管とLEDの測光](experiments/fluorescent/137-tube-lab/note.md) | 器具配光と管端の暗さ | A+B+D+E | 器具3621.109 lm、3席目は係数0.8でも+51.130 lx |
| 137 | [キセノンの観測雑音](experiments/discharge/137-xenon-noisy-gates/note.md) | ゲート数と検出力 | A+C+D | 試した中で4ゲートの理論SDが最小 |
| 138 | [GU10仮想測光](experiments/incandescent/138-spot-lab/note.md) | 出射位置と方向は独立にできるか | A+B+D+E | 配光137.711 lm、位置交換比で5 cmの追跡照度+34.361% |
| 138 | [キセノン不等幅ゲート](experiments/discharge/138-xenon-unequal-gates/note.md) | 読み出し4回の配分 | A+C+D | 合成条件で時定数ずれ検出率6.41→30.55% |
| 139 | [ネオン管と窓の昼光](experiments/neon/139-tube-lab/note.md) | 相互遮蔽・反射、管端と窓透過 | A+B+D+E | 外部176.191 lm、実測配光は未確認。窓直射と天空を分離 |
| 139 | [キセノン背景ドリフト](experiments/discharge/139-xenon-drift/note.md) | 一次背景補正が有利になる条件 | A+C+D | 4ゲートの線形背景変化12.89 lx超で有利 |
| 140 | [西窓と分光昼光](experiments/radiometry/140-daylight/note.md) | 屋外測定から室内の日変化を予測できるか | A+B+D+E | 303点で照度MAE 127.042 lx、290点で平均Δu′v′0.006459 |
| 140 | [キセノン発光前ゲート](experiments/discharge/140-xenon-background-gate/note.md) | 背景専用ゲートは有効か | A+C+D | 合成条件で理論標準偏差61.732%→0.241% |
| 141 | [天空HDRと透過・遮蔽](experiments/radiometry/141-sky-hdr/note.md) | 日射の過小評価を切り分ける | A+B+D+E | 校正外21点で照度MAE 487.90→133.70 lx、平均Δu′v′0.01850→0.01156 |
| 141 | [キセノンの同期誤差](experiments/discharge/141-xenon-sync/note.md) | 発光時刻ずれを許容できるか | A+B+C+D | 合成6ゲートで±31.25 µs内の偏りを解消 |
| 142 | [屋外測光と天空HDR](experiments/radiometry/142-outdoor/note.md) | 室内校正なしで照度を再現できるか | A+B+D+E | 別日21点でMAE 562.19→319.46 lx、色度差は悪化 |
| 142 | [キセノン同期ジッタ](experiments/discharge/142-xenon-jitter/note.md) | 同じ標準偏差でも窓幅は同じか | A+B+C+D+E | 最適半幅は分布により15.625と46.875 µs |
| 143 | [天空の方向分光](experiments/radiometry/143-patches/note.md) | 午前の西窓の青みと照度を分離できるか | A+B+D+E | 高度別分光と経験補正で午前MAE 375.18→65.42 lx |
| 143 | [キセノンのゲート分割](experiments/discharge/143-xenon-dual/note.md) | 飽和と読出し雑音を両立できるか | A+B+C+D | 合成条件で6→7読出し、最大偏り5.05→0% |
| 144 | [西窓の直射と建物反射](experiments/radiometry/144-afternoon/note.md) | 午後の測光器に太陽が直接届くか | A+B+D+E | 直射の欠落を白板と0.1%以内で照合。別日で一律倍率は悪化 |
| 144 | [キセノンのゲイン](experiments/discharge/144-xenon-gain/note.md) | ゲートごとにゲインを選べるか | A+B+C+D | 合成条件で読出し誤差の標準偏差61.44%減 |
| 145 | [太陽円盤と測光時間](experiments/radiometry/145-disk/note.md) | 部分遮蔽と雲の時間変化を分離できるか | A+B+D+E | 新規105点のMAEは円盤で2400→2168 lx、6分平均は悪化 |
| 145 | [キセノンの共通オフセット](experiments/discharge/145-xenon-offset/note.md) | 最大ゲインで誤差は最小か | A+B+C+D | 最終ゲートを4倍から2倍にして最悪RMSE 1.144→0.500% |
| 146 | [周縁減光と測光位置](experiments/radiometry/146-limb/note.md) | 太陽・開口・時計の影響を分けられるか | A+B+D+E | 位置1 cmで最大20372 lx、気象補間は相関改善も別5日で照度誤差が残る |
| 146 | [キセノンの読出しドリフト](experiments/discharge/146-xenon-drift/note.md) | 暗測定1回で補正できるか | A+B+C+D | 直線ドリフトなら読出し8→7回、二次変動で破綻 |
| 147 | [実写と遮光幅](experiments/radiometry/147-photo/note.md) | 写真推定幅は影と照度を両方改善するか | A+B+D+E | 111 mmで照度MAEは3492→3162 lx、影のずれは5.08→6.58 px |
| 147 | [キセノンの二次ドリフト](experiments/discharge/147-xenon-curvature/note.md) | 暗測定2回で二次項を除けるか | A+B+C+D | 合成条件で読出し9→8回、時刻丸めで偏りが残る |
| 148 | [実写HDRとカメラ応答](experiments/radiometry/148-hdr/note.md) | 見た目と測光の差を分けられるか | A+B+D+E | 別3日時RGB誤差86.70→23.32、照度は改善せず |
| 148 | [キセノンの周期誤差](experiments/discharge/148-xenon-clock/note.md) | 周期誤差相殺と読出し雑音は両立するか | A+B+C+D | 周期の別校正で読出し8→6回 |
| 149 | [奥の席と直射](experiments/radiometry/149-witness/note.md) | 奥の席で直射を推定できるか | A+B+D+E | 102点MAE 4664→3084 lx、11日の影は悪化 |
| 149 | [キセノン周期残差](experiments/discharge/149-xenon-tolerance/note.md) | 積算RMSE 1%を保てるか | A+B+C+D | 混合比未知で±858 ppmが十分 |
| 150 | [机の影と測光](experiments/radiometry/150-shadow/note.md) | 天空と太陽の強度だけで測光値を満たせるか | A+B+D+E | 17日席2は少なくとも4663 lx不足 |
| 150 | [キセノンジッタ](experiments/discharge/150-xenon-jitter/note.md) | 独立ジッタと共通ずれは等価か | A+B+C+D | 合成独立二値で30 nsまで1%以内 |
| 151 | [席2の半影](experiments/radiometry/151-aperture/note.md) | 時計補正で影が合うか | A+B+D+E | +30秒で別6日の通過点MAEは1971→2883 lx |
| 151 | [キセノンの相関](experiments/discharge/151-xenon-correlation/note.md) | 隣接相関だけで誤差は決まるか | A+B+C+D | 相関0.6でRMSE 1%判定が逆転 |
| 152 | [全可視の席間比](experiments/radiometry/152-angular/note.md) | 共通の直射倍率で合うか | A+B+D+E | 席ごとに逆方向の残差。弱い直射で参照補正が悪化 |
| 152 | [キセノンの最悪分布](experiments/discharge/152-xenon-bound/note.md) | 相関下限から積算誤差を保証できるか | A+B+C+D | 合成条件で隣接相関0.784以上なら1%以内 |
| 153 | [天板の多重反射](experiments/radiometry/153-table/note.md) | 反射率だけで席2が合うか | A+B+D+E | 黒でも17日11点全て超過。二次補間の平均差1.12 lx |
| 153 | [キセノンの合否検定](experiments/discharge/153-xenon-robust/note.md) | 全隣接相関の合否だけなら測定を減らせるか | A+B+C+D | 反転ゼロの固定回数で42→27回 |
| 154 | [受光器の縁](experiments/radiometry/154-rim/note.md) | 席2の誤差は同軸遮光で消えるか | A+B+D+E | 2 mm仮説は弱い直射の6日全てで悪化 |
| 154 | [キセノン逐次判定](experiments/discharge/154-xenon-sequence/note.md) | 途中で測定を打ち切れるか | A+B+C+D | 合成良品で平均512→298回 |
| 155 | [受光器の片側遮光](experiments/radiometry/155-side/note.md) | 窓と側板は別々に扱えるか | A+B+D+E | 半影で可視率の積が最大4.33ポイント過大 |
| 155 | [キセノンの反転見逃し](experiments/discharge/155-xenon-error/note.md) | 見逃しを含む逐次検定は可能か | A+B+C+D | 合成条件で誤合格37.58→4.05% |
| 156 | [半影の円帯積分](experiments/radiometry/156-strip/note.md) | 縦辺二つで共通可視率を積分できるか | A+B+D+E | 91時刻の可視率109.74→10.55 ms、上端では破綻 |
| 156 | [キセノン見逃し校正](experiments/discharge/156-xenon-calibration/note.md) | 未知の見逃し率で判定可能か | A+B+C+D | 一定率・独立条件で校正込み誤合格上限4.706% |
| 157 | [窓の上下端と縦辺](experiments/radiometry/157-corners/note.md) | 斜めの切り口も積分できるか | A+B+D+E | 上端反例を解消、163条件の窓通過率191.34→17.86 ms |
| 157 | [キセノン校正後の変動](experiments/discharge/157-xenon-drift/note.md) | 見逃し増加を許せるか | A+B+C+D | 最大5ポイント悪化で許容数12なら誤合格上限4.974% |
| 158 | [地面・隣棟・樹木の寄与](experiments/radiometry/158-outdoor/note.md) | 各群の消灯差を加算できるか | A+B+C+D+E | 屋外3群の単純加算で7.25〜8.02%過大 |
| 158 | [キセノン段階間依存](experiments/discharge/158-xenon-dependence/note.md) | 校正と本試験の独立性は必要か | A+B+C+D | 許容12で同じ不良例の誤合格2.69→16.34% |
| 159 | [屋外の反射率と実写](experiments/radiometry/159-exterior/note.md) | 窓外と室内は同時に改善するか | A+B+D+E | 個別倍率で屋外0.891→0.864 EV、建物は悪化 |
| 159 | [キセノンの参照監査](experiments/discharge/159-xenon-audit/note.md) | 完全参照を減らせるか | A+B+C+D | 合成条件で512回中384回監査、校正込み誤合格5%以下 |
| 160 | [窓の映り込みと葉の透過](experiments/radiometry/160-glass/note.md) | 葉と窓で屋外の誤差を説明できるか | A+B+C+D+E | 葉の透過で樹木1.015→0.883 EV、輪郭のずれは残る |
| 160 | [キセノン参照器の誤差](experiments/discharge/160-xenon-reference/note.md) | 参照器の見逃しに耐えられるか | A+B+C+D | 合成で見逃し15%以内なら監査394回で誤合格5%以下 |
| 161 | [撮像ぼけと直射](experiments/radiometry/161-blur/note.md) | 画素差で影位置を評価できるか | A+B+D+E | RGB最小で影位置悪化、背景変更だけの照度MAE下限3185 lx |
| 161 | [キセノン校正](experiments/discharge/161-xenon-calibration/note.md) | 参照器の校正込みで節約できるか | A+B+C+D | 参照646→579回、総閃光は増加 |
| 162 | [天空HDRと分平均](experiments/radiometry/162-sky/note.md) | 天空だけで日射を選べるか | A+B+D+E | 11日は改善、他6日で2507→2819 lx |
| 162 | [キセノン群内抽選](experiments/discharge/162-xenon-cluster/note.md) | 見逃しの集中に耐えるか | A+B+C+D | 独立群内抽選で誤合格5%以下、総閃光1144回 |
| 163 | [全天日射と撮影倍率](experiments/radiometry/163-closure/note.md) | 直達の急変を別列で確認できるか | A+B+D+E | 再構成でも急減、露出調整で全景と日向の評価が逆転 |
| 163 | [キセノン群間依存](experiments/discharge/163-xenon-block/note.md) | 群間相関に耐えるか | A+B+C+D | 合成保持率50%で8群おきに抽出し判定回復 |
| 164 | [分平均の混合](experiments/radiometry/164-mix/note.md) | 明暗比と照度は両立するか | A+B+D+E | 11日席1を±20%に収めると明暗比22%以上不足 |
| 164 | [キセノン混合間隔](experiments/discharge/164-xenon-spacing/note.md) | 群間隔を混ぜて節約できるか | A+B+D | 合成条件で閃光5540→5288回 |
| 165 | [HDRと机の位置ずれ](experiments/radiometry/165-hdr/note.md) | 位置ずれで照度と明暗比が両立するか | A+B+D+E | 11日席1±20%で明暗比は最低13.73%不足 |
| 165 | [キセノン保持率の上限](experiments/discharge/165-xenon-margin/note.md) | 保持率に幅があっても節約できるか | A+B+D | 合成0〜60%で総閃光7424→6944回 |
| 166 | [天板の光沢と昼光](experiments/radiometry/166-gloss/note.md) | 光沢で机と照度を説明できるか | A+B+C+D+E | 帯の誤差0.704→0.272 EV、照度は悪化 |
| 166 | [キセノンの保持率変動](experiments/discharge/166-xenon-drift/note.md) | 平均保持率で保証できるか | A+B+D | 平均60%でも誤合格6.16%の反例 |
| 167 | [反射率と帯の幅](experiments/radiometry/167-energy/note.md) | 等方反射率を揃えても粗さで変わるか | A+B+D+E | α0.08は幅誤差4.77 px、位置はα0.30が優位 |
| 167 | [キセノンの局所間隔](experiments/discharge/167-xenon-schedule/note.md) | 局所上限で検査を短縮できるか | A+B+D | 合成前後半列で最悪値固定619724→8104閃光 |
| 168 | [天板法線と反射位置](experiments/radiometry/168-normal/note.md) | 1°で明るい帯が動くか | A+B+D+E | 中央帯の移動は1 px以下、位置誤差は10 px以上 |
| 168 | [キセノン上限誤差](experiments/discharge/168-xenon-bound/note.md) | 局所上限の過小評価に耐えるか | A+B+D | 合成で4ポイントの余裕に816閃光追加 |
| 169 | [天板の直射経路](experiments/radiometry/169-path/note.md) | 帯は窓のどこで決まるか | A+B+D+E | 遮光幅+10 mmで位置14→3 px、照度悪化 |
| 169 | [キセノンの誤差予算](experiments/discharge/169-xenon-budget/note.md) | 保持回数を考慮して節約できるか | A+B+D | 合成で11924→10668閃光 |
| 170 | [遮光端と受光位置](experiments/radiometry/170-offset/note.md) | 位置で幅変更を補えるか | A+B+D+E | 等変位10 mmで直射差1 lx未満、17日席2は過大 |
| 170 | [キセノン検査の損益](experiments/discharge/170-xenon-cost/note.md) | 推定費を何回で回収するか | A+B+D | 合成6対共有で周期再生時9回目 |
| 171 | [受光角と背景光](experiments/radiometry/171-yaw/note.md) | 受光面を回して別日も合うか | A+B+D+E | 13°で別12日MAE2009→1588 lx、10日で悪化 |
| 171 | [キセノンの隠れた保持](experiments/discharge/171-xenon-hidden/note.md) | 観測から保持を識別できるか | A+B+D | 合成で見逃し率未知なら一致率だけでは識別不可 |
| 172 | [受光応答と局所遮蔽](experiments/radiometry/172-response/note.md) | 縁を角度だけで近似できるか | A+B+C+D+E | 3 mm仮説で直射差最大944 lx、背景追跡26→2回 |
| 172 | [キセノンの遅延観測](experiments/discharge/172-xenon-lag/note.md) | 保持率を識別できるか | A+B+D | 合成定常条件で早期終了により期待閃光約29〜32%減 |
| 173 | [入射方向と日射変動](experiments/radiometry/173-direction/note.md) | 角度だけで説明できるか | A+B+D+E | 近い32組中20組が共通応答の上限超過 |
| 173 | [キセノンの初期分布](experiments/discharge/173-xenon-start/note.md) | 初期分布を消せるか | A+B+D | 遅延の無作為化で期待閃光16.67%減 |
| 174 | [日射変動の光路別寄与](experiments/radiometry/174-paths/note.md) | 時間補正が効く光路は何か | A+B+D+E | 直射305、反射58、天空12 lx改善、遮蔽時は反射が悪化 |
| 174 | [キセノンの遅延選択](experiments/discharge/174-xenon-selection/note.md) | 全体が公平なら十分か | A+B+D | 初期状態別49/51%で誤認証ほぼ100%、間引きで0.041% |
| 175 | [太陽像と日射急変](experiments/radiometry/175-core/note.md) | 翌分混合を止められるか | A+B+D+E | 13日除外で弱時のみ8°判定は1027→1021 lx |
| 175 | [キセノンの選択確率誤差](experiments/discharge/175-xenon-margin/note.md) | 閾値で補えるか | A+B+D | ±0.001で最小検出力84.3% |
| 176 | [複数席の共通変動](experiments/radiometry/176-seats/note.md) | 隣席で直射を推定できるか | A+B+D+E | 校正後の両席非負で2307→1153 lx、部分・不可視で悪化 |
| 176 | [キセノンの誤差配分](experiments/discharge/176-xenon-budget/note.md) | 校正と認証の配分 | A+B+D | 400万回、校正枠10%で検出力下限85.23% |
| 177 | [共通積算窓の到達限界](experiments/radiometry/177-window/note.md) | 時間混合で3席を説明できるか | A+B+D+E | 自由混合でも52/103日時で相対RMS下限10%超 |
| 177 | [キセノンの校正分布](experiments/discharge/177-xenon-integral/note.md) | 下限の保守性は | A+B+D+E | 400万回、校正枠10%で平均検出力95.73〜95.76% |
| 178 | [天空分布と分内変動](experiments/radiometry/178-skymap/note.md) | 日射の低下だけで3席が合うか | A+B+D+E | 中央天空だけで席1と3が実測の1.15、1.18倍 |
| 178 | [キセノンの校正後変動](experiments/discharge/178-xenon-drift/note.md) | ドリフトの影響 | A+B+D | 0.002低下で旧誤認証率0.240%以上 |
| 179 | [天空方向別の寄与](experiments/radiometry/179-sectors/note.md) | 単一領域の減光で合うか | A+B+D+E | 方位180〜225°の低空が最良でも最大誤差10.77% |
| 179 | [キセノンの再校正](experiments/discharge/179-xenon-recheck/note.md) | 何回分残すか | A+B+D | 合成試験で直近11回の条件付き検出力81.26% |
| 180 | [低空の欠測補間](experiments/radiometry/180-horizon/note.md) | 低空の欠測が主因か | A+B+D+E | 隠したセルの誤差32.3→28.1%、席2は太陽除外半径の影響大 |
| 180 | [キセノン認証中の変動](experiments/discharge/180-xenon-live/note.md) | 中央で校正できるか | A+B+D | 合成一定条件の検出力18.33→74.63% |
| 181 | [直達日射計の受入角](experiments/radiometry/181-acceptance/note.md) | 円形開口で改善するか | A+B+D+E | 3席MAE5862→5837 lx、席2は悪化 |
| 181 | [キセノンの分割校正](experiments/discharge/181-xenon-split/note.md) | 時刻別余裕と分割の比較 | A+B+D+E | 中央一括・時刻別で一定時検出力86.62% |
| 182 | [太陽周辺の対称成分](experiments/radiometry/182-halo/note.md) | 対称なにじみで説明できるか | A+B+D+E | 11環の単調成分上限中央値29.4%、全除去で悪化 |
| 182 | [キセノンの校正時刻](experiments/discharge/182-xenon-monitor/note.md) | 校正中心を移す効果 | A+B+D+E | 閾値161595を維持し因子9→8 |
| 183 | [太陽像の局所位置合わせ](experiments/radiometry/183-center/note.md) | 投影ずれと照度誤差の関係 | A+B+D+E | 30 px 80%で中央値3.09→0.32°、席2は一部悪化 |
| 183 | [キセノンの有限時間校正](experiments/discharge/183-xenon-center/note.md) | 校正期間の影響 | A+B+D+E | 全期間の1/16以内で瞬時と同じ余裕 |
| 184 | [天空の輝点追跡](experiments/radiometry/184-track/note.md) | 予測位置なしで追跡できるか | A+B+D+E | 併用の最大角度差13.39→1.61°、時間項が効くのは1件 |
| 184 | [単一装置の校正休止](experiments/discharge/184-xenon-span/note.md) | 休止をどこに置くか | A+B+D+E | 幅0.25で中央校正の条件付き検出力81.26% |
| 185 | [副像候補と照度](experiments/radiometry/185-ghost/note.md) | 放射方向に動くか | A+B+D+E | 直交差中央値1.58 px、置換で3席MAE悪化 |
| 185 | [キセノン校正後の待機](experiments/discharge/185-xenon-gap/note.md) | 待機で最適位置が変わるか | A+B+D+E | 待機0.5で12区間後の検出力70.90% |
| 186 | [固定境界と副像](experiments/radiometry/186-rim/note.md) | 暗部境界に沿うか | A+B+D+E | 27件とも内側、距離中央値9.15 px。空マスク再利用で25%減 |
| 186 | [キセノン校正後の過渡応答](experiments/discharge/186-xenon-delay/note.md) | 直後の変動を扱えるか | A+B+D+E | 待機0.25、時定数0.125で検出力64.42→68.37% |
| 187 | [太陽高度と副像](experiments/radiometry/187-altitude/note.md) | 昼に外挿できるか | A+B+D+E | 21組中13組が逆側、別日11組の置換で悪化 |
| 187 | [校正後の不連続変化](experiments/discharge/187-xenon-jump/note.md) | 跳びの上限と校正時刻 | A+B+D+E | 0.001654以上で観測後校正が最適 |
| 188 | [同日連続HDRと副像](experiments/radiometry/188-series/note.md) | 両側が同時に現れるか | A+B+D+E | 40%で7件、50%で0件。XXXの意味は未確認 |
| 188 | [校正前後の跳び](experiments/discharge/188-xenon-policy/note.md) | 校正位置と判定閾値 | A+B+D+E | 候補配置13617→801 |
| 189 | [両側の照度寄与](experiments/radiometry/189-sides/note.md) | 輝点を別々に置換 | A+B+D+E | 逆側置換で非直達MAE 283→262 lx、席3は悪化 |
| 189 | [キセノンの総量制約](experiments/discharge/189-xenon-control/note.md) | 校正位置 | A+B+D | 平均下限101→2評価 |
| 190 | [受光方位の別日検証](experiments/radiometry/190-yaw/note.md) | 席間の偏差 | A+B+D+E | +5°で別日MAE 12.51%減、直達なしでは悪化 |
| 190 | [キセノン校正と群平均](experiments/discharge/190-xenon-budget/note.md) | 群別の対数項 | A+B+D | 16→1項、J=0.050で閾値差1 |
| 191 | [雲と太陽反射](experiments/radiometry/191-cloud/note.md) | 窓の影と強度を分離 | A+B+D+E | 太陽補間で別7日1369→1273 lx |
| 191 | [キセノンの裾確率](experiments/discharge/191-xenon-tail/note.md) | 二項上界 | A+B+D | J=0.004で閾値150増 |
| 192 | [天空HDRの急減判定](experiments/radiometry/192-contrast/note.md) | 太陽近傍比で予測 | B+D+E | 別7日で誤検出19件、採用保留 |
| 192 | [キセノンの平均条件](experiments/discharge/192-xenon-limit/note.md) | 二項上界の適用域 | A+B+D | J=0.020で閾値150増 |
| 193 | [太陽周辺の対向明暗差](experiments/radiometry/193-gradient/note.md) | 同時刻比較と減光量 | A+B+D+E | 内環22/28、最適倍率0.996863 |
| 193 | [キセノンの共有変動](experiments/discharge/193-xenon-bound/note.md) | 独立性の限界 | A+B+D | ±0.0001で許容超過 |
| 194 | [日射履歴と天空画像](experiments/radiometry/194-history/note.md) | 翌分気象なしで補間 | A+B+D+E | 別7日で1369→1601 lx、補正を保留 |
| 194 | [キセノンの群内変動](experiments/discharge/194-xenon-common/note.md) | 群数と裾確率 | A+B+D | 4096群で独立閾値と一致 |
| 195 | [安定時の席間比](experiments/radiometry/195-ratio/note.md) | 共通方位と席別倍率 | A+B+D+E | 別日安定時7241→4039 lx、席別倍率2397 lx |
| 195 | [キセノンの群間相関](experiments/discharge/195-xenon-block/note.md) | 4096群の隣接相関 | A+B+D | 相関0.8で独立閾値は不適 |
| 196 | [角度応答と非負性](experiments/radiometry/196-response/note.md) | 席間差を分離 | A+B+D+E | 席2で7/10が直達だけで実測超過 |
| 196 | [非対称キセノン変動](experiments/discharge/196-xenon-chain/note.md) | 共分散一致の限界 | A+B+D | 相関0.999で下側確率0.002819 |
| 197 | [全光路の受光応答](experiments/radiometry/197-allpaths/note.md) | 反射にも同じ応答 | A+B+D+E | 全体2105→1952 lx、非直達は悪化 |
| 197 | [キセノンの三次積](experiments/discharge/197-xenon-skew/note.md) | 低状態の推定 | A+B+D | 4096群でもノイズ過大 |
| 198 | [非直達の日別制約](experiments/radiometry/198-constrained/note.md) | 共通二次応答の限界 | A+B+D+E | 2 seed平均で全9分割の可行解は無補正のみ |
| 198 | [キセノンの集計長](experiments/discharge/198-xenon-noise/note.md) | 三次積の分散 | A+B+D | 2048群で標準偏差20.80 |
| 199 | [席別制約と独立seed](experiments/radiometry/199-seats/note.md) | 非零解の再検証 | A+B+D+E | 11日を外すと2席で非零解、検証日は悪化 |
| 199 | [キセノン保持率の誤差](experiments/discharge/199-xenon-pool/note.md) | 三次積の偏り | A+B+D | 2048群で54.51→38.95% |
| 200 | [席2の時刻別寄与](experiments/radiometry/200-influence/note.md) | 11日の悪化を分解 | A+B+D+E | 16:00または16:06の除外で逆転 |
| 200 | [キセノンの許容偏り](experiments/discharge/200-xenon-pulse/note.md) | 三次積のRMSE | A+B+D | 1024群で23.12→17.35 |
| 201 | [同入射角帯と席2](experiments/radiometry/201-angle/note.md) | 日射安定時の応答 | A+B+D+E | 一次倍率は非直達300→678 lxに悪化 |
| 201 | [キセノンの連続保持率](experiments/discharge/201-xenon-risk/note.md) | 最悪RMSE | A+B+D | 1024群で17.3455 |
| 202 | [共通透過の円盤境界](experiments/radiometry/202-cone/note.md) | 方向別透過の限界 | A+B+D+E | 背景±25%でも21件全て範囲外 |
| 202 | [キセノンの独立列](experiments/discharge/202-xenon-range/note.md) | 倍率の転換 | A+B+D | 1024群で130列から転換 |
| 203 | [窓面の通過位置](experiments/radiometry/203-footprint/note.md) | 両席の領域は重なるか | A+B+D+E | 外面の境界箱は最小0.281 m離れる |
| 203 | [キセノンの連続列](experiments/discharge/203-xenon-model/note.md) | 列間相関 | A+B+D | 2048群の転換1351→1773列 |
| 204 | [窓の領域別透過](experiments/radiometry/204-zones/note.md) | 背景も再輸送 | A+B+D+E | 矩形内変更で全体25.25%減、非直達は悪化 |
| 204 | [キセノンの収録間隔](experiments/discharge/204-xenon-link/note.md) | 列間相関と固定時間 | A+B+D | 2048群で休止により固定時間分散2.27倍 |
| 205 | [吸収スペクトルと領域幅](experiments/radiometry/205-depth/note.md) | 灰色と境界の影響 | A+B+D+E | 灰色との差7.30 lx、領域拡大との差180.68 lx |
| 205 | [キセノンの休止条件](experiments/discharge/205-xenon-gap/note.md) | 休止時の相関 | A+B+D | 2048群で探索4097→57候補 |
| 206 | [吸収領域の分離](experiments/radiometry/206-split/note.md) | 片側の影響と加算 | A+B+D+E | 非直達の順序平均は−8.07と+33.92 lx |
| 206 | [キセノン休止後のずれ](experiments/discharge/206-xenon-pause/note.md) | 更新確率の許容域 | A+B+D | 2048群で±0.00446 |
| 207 | [領域2の半減](experiments/radiometry/207-half/note.md) | 天空と反射日光 | A+B+D+E | 非直達MAE 360.90 lx、全体は全量が優位 |
| 207 | [キセノンの休止中の変化](experiments/discharge/207-xenon-shift/note.md) | 最悪分散 | A+B+D | ±0.01のずれで休止なしが優位 |
| 208 | [窓の時系列評価](experiments/radiometry/208-days/note.md) | 直達と背景の誤差下限 | A+B+D+E | 後半MAE 38.07%減、非直達は悪化 |
| 208 | [キセノン休止閾値](experiments/discharge/208-xenon-threshold/note.md) | 分布ずれ | A+B+D | 1024群で限界±0.005680 |
| 209 | [急変時の席間比](experiments/radiometry/209-sync/note.md) | 気象補間と反射 | A+B+D+E | 後半MAE 784.35 lx、席間比には限界 |
| 209 | [キセノン休止の改善保証](experiments/discharge/209-xenon-robust/note.md) | 最低改善率 | A+B+D | 0.1%要求時に1024群と2048群で休止11群 |
| 210 | [天空方位と席間比](experiments/radiometry/210-angular/note.md) | 水平照度固定 | A+B+D+E | 三席一致の最小最大倍率6.237 |
| 210 | [キセノン共通休止](experiments/discharge/210-xenon-common/note.md) | 休止と校正 | A+B+D | 休止は共用可能、校正は±40%を超過 |
| 211 | [隣接天空と窓](experiments/radiometry/211-neighbors/note.md) | 環内外の変化 | A+B+D+E | 席1の窓と分布の交差差420.01 lx |
| 211 | [キセノン整数補正](experiments/discharge/211-xenon-calibration/note.md) | 校正共用 | A+B+D | ±0.005で休止17群まで誤差40%以内 |
| 212 | [太陽方向と気象時刻](experiments/radiometry/212-motion/note.md) | 半影の適応積分 | A+B+D+E | 直達評価2975→695、平均差0.0814 lx |
| 212 | [キセノン校正の量子化](experiments/discharge/212-xenon-range/note.md) | 固定小数点 | A+B+D | 小数部15ビットで最悪39.99825% |
| 215 | [反射日光の追随](experiments/radiometry/215-reflected/note.md) | 太陽方向と背景補間 | A+B+D+E | +50秒で固定差17.01、補間差1.03 lx |
| 215 | [キセノンの校正余裕](experiments/discharge/215-xenon-margin/note.md) | 利得変動 | A+B+D | 17ビットで許容幅±49.67 ppm |
| 216 | [白が同じLEDと反射色](experiments/led/216-metamer/note.md) | XYZと追加1成分 | A+B+D+E | 28材質中23材質でΔE00が1超、固定4基底で復元可能 |
| 216 | [前後6分の天空HDR](experiments/radiometry/216-hdr/note.md) | 窓上部と反射日光の校正 | A+B+D+E | 全119時刻MAE 1049.61→963.29 lx、後半11.72%減 |
| 217 | [実測LEDの4基底外残差](experiments/led/217-residual/note.md) | 分光と材質XYZの最小二乗 | A+B+D+E | 未使用14材質の平均ΔE00は1.80815→0.48573 |
| 217 | [2月の未使用日](experiments/radiometry/217-feb/note.md) | 天空HDRと窓の固定補正 | A+B+D+E | 81点のMAEは固定216で829.14、SPA＋席別で648.39 lx。26日は悪化 |
| 218 | [LEDの2回反射](experiments/led/218-transfer/note.md) | 材質XYZ校正の転移 | A+D+E | 105組で平均ΔE00はRGB 1.04477→4基底0.47771、22組悪化 |
| 218 | [経路別窓補正の固定検証](experiments/radiometry/218-transfer/note.md) | 5日60点・2月26日診断 | A+D+E | 席別比MAE 889.123→773.207 lx、直達群は悪化 |
| 128 | [ブラックライトと蛍光材](experiments/discharge/128-uv-fluorescence/note.md) | UV総量で再放射を決められるか | A+B+D+E | 実測4試料でUVを落とすと想定入力の輝度を80.42–91.92%過小評価 |
| 127 | [OLEDの角度色と半影](experiments/oled/127-panel/note.md) | 等光束で影は変わるか | A+B+E | 机上の10–90%幅が小型4 px、面光源53 px |
| 127 | [炎の横揺れと光度](experiments/combustion/127-flame-weight/note.md) | 時間率で影を表せるか | A+B+D+E | 位相で中央の光量比30.90–69.10% |
| 126 | [キセノンと放物面鏡](experiments/discharge/126-xenon/note.md) | 点近似は集光後も使えるか | A+D+E | 中央60990→20040 lx |
| 126 | [炎の横揺れ](experiments/combustion/126-flame-motion/note.md) | 長い露光は安全か | A+D+E | 8周期8点では93.286ポイントの誤差例 |
| 125 | [水銀灯と高天井セード](experiments/discharge/125-mercury/note.md) | 等光束の赤面 | A+D+E | 透明形59.964、蛍光形139.878 lm/klm |
| 125 | [蝋燭の半影](experiments/combustion/125-flame-shadow/note.md) | 炎の高さを省けるか | A+D+E | 高さ30 mmで半影3.33–270 mm |
| 124 | [高圧放電灯5種](experiments/discharge/124-hp/note.md) | 同光束で赤面は揃うか | A+D+E | HP1/2で117.031/246.793 lm |
| 124 | [蝋燭2灯](experiments/combustion/124-flame-pair/note.md) | 中点で代用できるか | B+E | 中心1%境界0.61288112 m |
| 123 | [カメラ光路の条件付き分割](experiments/simulation/123-conditional-splitting/note.md) | 前半を共有し後半を分割して期待値を保てるか | A + B + C + E | 固定の抽象予算で分割1/4の解析RMSE0.004471689/0.002778323 |
| 123 | [OLEDの二成分劣化](experiments/oled/123-independent-test/note.md) | 混合劣化を単一指数で表せるか | A + B + D + E | 仮想条件2000 hで単一指数は22.761032614%過小 |
| 122 | [同心球殻の内部反射と遮蔽](experiments/simulation/122-concentric-shell/note.md) | 中心点光源で曲面の内部反射を省けるか | A + B + C + D | 反対方向への脱出率0.063292654、遮蔽ありの脱出率0.973310768 |
| 122 | [OLED封止面の再反射](experiments/oled/122-independent-test/note.md) | 背面再反射を一回で打ち切れるか | A + B + C + D + E | 仮想R=0.2・T=0.7・ρ=0.8で一回近似は16%過小 |
| 121 | [平行板を通る屈折接続](experiments/simulation/121-planar-refraction/note.md) | 面積抽選と半球抽選は同じ一次透過を評価するか | A + B + C + E | 仮想例で平均0.012389088083と0.012399015419、差の標準誤差0.000118234135 |
| 121 | [OLEDの偏光と偏光子](experiments/oled/121-independent-test/note.md) | 同じRGBで偏光子越しも一致するか | A + B + C + D | 偏光度0.8の仮想例で透過0.1〜0.9 |
| 120 | [カメラ側のガラスと光路分割](experiments/simulation/120-glass-path-classes/note.md) | 可視光源だけ補えば欠落は解消するか | A + B + C + D | カメラと拡散面の間のガラス経路は別に残る |
| 120 | [OLEDの走査位相とローリングシャッター](experiments/oled/120-independent-test/note.md) | 時間平均で各行の露光を置換できるか | A + B + D + E | 同期した仮想例では縞がなくても平均1.206748336 |
| 119 | [石英ガラス板の界面反射](experiments/incandescent/119-silica-fresnel/note.md) | 透明な板として両面を省けるか | A + B + C + E | 理想垂直入射の550 nm透過率0.932451271、光子抽選でも検証 |
| 119 | [傾いたOLED円板と遠方近似](experiments/oled/119-independent-test/note.md) | 傾斜による近接照度の誤差は | A + B + D + E | h/R=2、30°で遠方近似は14.564370291%過大 |
| 118 | [有界GPUループと確率打ち切り](experiments/incandescent/118-bounded-loop/note.md) | 固定展開をループに変えて経路を保てるか | A + B + C + E | 12条件のGPU追跡でビット一致、追跡部分の中央値0.053494→0.008093秒 |
| 118 | [OLED面内の分光むら](experiments/oled/118-independent-test/note.md) | 全光束が同じなら近接分光も同じか | A + B + D + E | 仮想帯のh/R=1、x/R=±1で検出値差±24.445824720% |
| 117 | [反射面の区画と方位平均](experiments/incandescent/117-facet-rotation/note.md) | 方位平均から傾く向きを特定できるか | A + B + E | 光軸回転では方位平均が変わらず向きを特定できない |
| 117 | [OLED発光欠損の近接照度](experiments/oled/117-independent-test/note.md) | 同じ総光束なら近接照度は同じか | A + B + D + E | 仮想帯状面の中央欠損でh/R=1の照度は−7.033538869% |
| 116 | [フィラメント交差の保守球](experiments/incandescent/116-filament-culling/note.md) | 詳細交差を省いて結果を保てるか | A + B + E | 5 seedで結果一致、CPU詳細判定を19999380→1441018件 |
| 116 | [OLED勾配と遮蔽](experiments/oled/116-independent-test/note.md) | 遮蔽時に輝度むらを省けるか | A + B + C + D + E | 仮想半円遮蔽で一様近似の偏り−22.522913161% |
| 115 | [フィラメントと反射鏡の光線追跡](experiments/incandescent/115-filament-reflector/note.md) | 形状から実測配光を説明できるか | A + B + C + E | 仮想円錐・コイルは光束を揃えても実測配光と相対RMS差0.3142042687589047 |
| 115 | [OLEDの立体角抽選](experiments/oled/115-independent-test/note.md) | 面積一様より近接照度の分散を減らせるか | A + C + E | h/R=1の仮想例で分散比0.056946735、速度未測定 |
| 114 | [ハロゲン配光の投影](experiments/incandescent/114-spot-projection/note.md) | 角度別配光を投影テクスチャにできるか | A + B + E | 合成関数の7方向は1024²で最大絶対差0.0001227179 |
| 114 | [OLED面内の輝度分布](experiments/oled/114-independent-test/note.md) | 同一光束でも近接照度は変わるか | A + B + D + E | 仮想例でh/R=1の照度は一様面より20%増 |
| 113 | [ハロゲンの方位別配光](experiments/incandescent/113-halogen-azimuth/note.md) | 方位平均は各方向の照度を保つか | A + B + D + E | 仮想例では平均半値角で平均比±18.675629%、総光束は一致 |
| 113 | [OLED角度依存と近接照度](experiments/oled/113-independent-test/note.md) | 正面輝度と総光束から近接照度が決まるか | A + B + D + E | 仮想例では距離が半径と等しいとき照度差25% |
| 112 | [光源別・散乱回数別の分光パス](experiments/simulation/112-spectral-light-path/note.md) | 光源と経路を分けた寄与を足し戻せるか | A + C | 固定深さでは線形加算できるが差分に負の標本誤差が出る |
| 112 | [OLEDの輝度勾配](experiments/oled/112-independent-test/note.md) | 同じ光束でも近接照度が変わるか | A + B + D + E | 高さが半幅と等しく片側へ半幅ずれると照度差±22.917961% |
| 110 | [混合光と製品状態の波長抽選](experiments/simulation/110-mixed-wavelength/note.md) | 光源構成と経年光束で分散はどう変わるか | A + C + D + E | 混合光の水面は通常比0.827356287、環境光のみの空は強い重点で10.695654692倍 |
| 110 | [キセノンとローリングシャッター](experiments/discharge/110-independent-test/note.md) | 短いフラッシュを各行は同じ露光で受けるか | A + D + E | 仮定した波形では開始4 msで1080行中765行が総光量の1%未満 |
| 109 | [波長抽選と水たまり](experiments/simulation/109-spectral-importance/note.md) | 不偏な重点抽選で水面のノイズは減るか | C + D + E | 仮定した屋外の水面で同4096 sppの標準誤差RMS比0.325222、計測時間37.094→40.619秒 |
| 109 | [白熱円柱の自己遮蔽](experiments/incandescent/109-independent-test/note.md) | 円柱を単純に足せるか | A + E | 間隔2Rの軸垂直方位平均は単純和の0.818310倍 |
| 108 | [実測LPSと街灯の屋外比較](experiments/simulation/108-sodium-street/note.md) | 測定された分光と配光資料で色や照り返しを比較できるか | A + E | LICA色度を再現、GR100断面の回転対称近似を8575 lmに正規化 |
| 108 | [蛍光体二成分の有限露光](experiments/fluorescent/108-independent-test/note.md) | 周期平均の成分比は露光窓でも保たれるか | A + D + E | 仮想二成分の遅い成分は周期平均50%、6〜10 ms窓で96.761147% |
| 107 | [ナトリウム灯の分光比較室](experiments/simulation/107-sodium-scene/note.md) | 視感積分を揃えた光源で色票はどう変わるか | A + E | 1 nm格子の仮想青色票は広帯域光比0.44186457 |
| 107 | [キセノンフラッシュの有限露光](experiments/discharge/107-independent-test/note.md) | 同じ総光量の瞬間パルスは短時間露光を再現するか | A + D + E | 仮想波形の0.1〜0.3 msの積算は0.383400 lx s、瞬間近似は0 |
| 106 | [重なる遮蔽物と可視率](experiments/simulation/106-overlap-shadow/note.md) | 個別可視率の積で照度が求まるか | A + D + E | 半円の遮蔽2つで個別積0.25でも真値0〜0.5 |
| 106 | [ネオン管の端部暗部](experiments/neon/106-independent-test/note.md) | 同じ光束の一様管は近接照度を保つか | A + E | 仮定した暗部で中央+24.6330%、管端付近−72.3638% |
| 105 | [面の発光むら](experiments/emission/105-panel-profile/note.md) | 同一光束の近接照度 | A + E | 距離/半径1で中央寄り+22.741%、周辺寄り−22.741% |
| 105 | [二灯の位相と露光](experiments/emission/105-light-test/note.md) | 有限露光で平均は一定か | A + D + E | 仮定した100 Hz二灯の1 ms露光は42.618937〜357.381063 lx |
| 103 | [店舗の微細反射と撮影光学](experiments/simulation/103-facets/note.md) | 実測PSFの後に反射点は残るか | B + C + E | 天板の反射は残るが、棚の瓶はノイズ推定が大きい |
| 103 | [反射と周辺光源](experiments/vision/103-glare/note.md) | 光子を合算すると何を失うか | A + B + D + E | 仮想光源と反射点の距離の違いが消える |
| 102 | [Warm Barの材質と光学](experiments/simulation/102-warm-bar/note.md) | 実写環境で深度と材質の影響を分けられるか | B + C + E | 深度16→48で平均Y差0.05%未満、液体吸収除去は瓶で+3.45%。回折と散乱を分離 |
| 102 | [木目と細い反射](experiments/vision/102-reflection/note.md) | 仮想観察者の検出は木目方向で変わるか | A + B + D + E | 木目と反射の方向が一致すると検出指標が下がる例 |
| 101 | [実写HDRと表示変換](experiments/simulation/101-interior/note.md) | 室内の明暗差はどこで縮むか | B + E | Warm Barで6.15段から現行3.60段、比較案4.52段 |
| 101 | [白飛びと仮想順応](experiments/vision/101-highlight-area/note.md) | 白飛び面積だけで影響を決められるか | A + B + D + E | 飽和前の輝度で誤差が変わる |
| 100 | [細い支柱と鏡面反射](experiments/simulation/100-reflection/note.md) | 同時間で棚の反射を改善できるか | B + C + E | 斜め配置で反射421→1274画素、追加独立で反射ノイズ20.99%減、全景5.99%増 |
| 100 | [細い反射像の位置と幅](experiments/vision/100-glints/note.md) | 画素分配で散乱後の幅も保てるか | A + D + E | 隣接2点配分は重心を保つが分散を増やす |
| 99 | [棚の縦光源と抽選](experiments/simulation/99-glints/note.md) | 店舗の壁と瓶でノイズを減らせるか | B + C | 固定抽選の変更で壁62.20%、全体53.68%低減 |
| 99 | [小さな反射の縮小](experiments/vision/99-glints/note.md) | トーン変換順で順位が変わるか | A + B + D + E | 仮想例で4/9以下なら反転 |
| 98 | [乳白球の三次元散乱](experiments/simulation/98-shell/note.md) | 分光輸送の係数を学習できるか | B + C + D + E | 光源生成27.54倍、面RMS .002887。最速はLUT |
| 98 | [散乱幅と順応](experiments/vision/98-spectral/note.md) | 順応範囲で符号が変わるか | A + D + E | 仮想応答の符号が反転 |
| 97 | [連続輝度とTensor Core](experiments/simulation/97-continuous/note.md) | 32段化と推論負荷を減らせるか | B + C + E | ニューラル表面RMSが95.98%低下、店舗用推論はFP32比3.79倍 |
| 97 | [連続勾配と視覚](experiments/vision/97-continuous/note.md) | 平均範囲が広いほど段差は消えるか | A + D + E | 平均幅によって段差の応答差が再び増える |
| 96 | [多次元の発光板と乳白層](experiments/simulation/96-volume/note.md) | 形状と散乱が変わるとどの近似が有利か | B + C + E | 未学習128条件でニューラルの表面RMS 0.000336。大規模GPU評価はLUT最速 |
| 96 | [複数灯の順応](experiments/vision/96-adaptation/note.md) | 補正位相を共用できるか | A + D + E | 仮想順応輝度の分散は灯間の相関にも依存 |
| 95 | [乳白球と内部発光板](experiments/simulation/95-globe/note.md) | 4方式でGPU時間と誤差はどう変わるか | A + C + E | 固定器具の大規模評価はLUT優位、4位相平均の最大差1.83e−6 |
| 95 | [内部発光板の見分け](experiments/vision/95-globe/note.md) | 球の投影径と明暗差の関係は | A + D + E | 仮想ぼけで2枚の明暗差は縮小 |
| 94 | [初回交点と光源抽選](experiments/simulation/94-spatial/note.md) | 空間別に学習すると得か | C + D + E | RGBノイズは64 sppで1.04%減、36秒枠で4.60%増。別途2枚の内部発光板を比較 |
| 94 | [タイル境界と順応](experiments/vision/94-seams/note.md) | 同じ誤差分布でも境界は生じるか | A + D + E | 振幅配置だけで仮想応答が変化 |
| 93 | [店舗の光源選択](experiments/simulation/93-light-selection/note.md) | 同時間で分光描画のノイズを減らせるか | C + D + E | 52秒枠でRGBノイズ18.05%減。同一spp換算6.11%減 |
| 93 | [順応と突出ノイズ](experiments/vision/93-noise/note.md) | 同じ分散で応答は一致するか | A + D + E | 仮想順応では突出型と対称型で差 |
| 92 | [偏心球と光源選択](experiments/simulation/92-opal/note.md) | 発光面と抽選を分離できるか | A + B + C + D + E | 16帯でRMS 0.0355。学習抽選は灯番号逆転で分散悪化。[描画・実測](renderer/92.md) |
| 92 | [視覚と空間相関](experiments/vision/92-vision/note.md) | 画素RMSだけで選べるか | A + B + C + D + E | 仮想視覚で順位逆転 |
| 92 | [経年照度の重み](experiments/led/92-aging/note.md) | 過去の重みは有効か | A + B + D + E | 相対RMS改善でも中央値は悪化 |
| 91 | [瓶と液体の共有境界](experiments/simulation/91-glass-liquid/note.md) | 内壁に空気を挟むとどうなるか | A + B + D + E | 法線直進成分を11.60%過小評価。手曲げ管と分光照明を描画 |
| 91 | [二重管の暗部](experiments/vision/91-vision/note.md) | 隣管の散乱を省けるか | A + B + D + E | 仮想条件の暗部中央値で32.12%過小評価 |
| 91 | [車線と経年補間](experiments/led/91-aging/note.md) | 中央の測定を足すと改善するか | A + B + D + E | 24点で両端直線より折れ線と二次補間の誤差中央値が増加 |
| 90 | [移動する放電縞](experiments/neon/90-striation-exposure/note.md) | 露光で縞は消えるか | A + B + D + E | 正弦進行波は整数周期で一様化。木床とガラス瓶を含む店舗で比較 |
| 90 | [ネオンの表示圧縮](experiments/vision/90-neon-vision/note.md) | 管のむらが見えなくなるか | A + D + E | 仮想20%変調の中心ピークが高輝度圧縮で約0.42%に低下 |
| 90 | [経年変化の空間補間](experiments/led/90-aging-change/note.md) | 両端車線から内側を推定できるか | A + B + D + E | 線形補間で中央値改善、最大誤差は約11.91%残る |
| 89 | [窓と店内の視差](experiments/simulation/89-window-parallax/note.md) | 発光板で視差を再現できるか | A + B + D + E | 正対時の奥行き5 mで横移動0.5 mなら21.12 px差。CC0家具で店舗を立体化 |
| 89 | [順応の時定数](experiments/vision/89-shop-adaptation/note.md) | 明暗の収束率だけ合わせればよいか | A + B + D + E | 仮想順応の周期定常値に差が残る |
| 89 | [車線別の経年照度](experiments/led/89-aging-distribution/note.md) | 経年照度を単一倍率で表せるか | A + D + E | DOE南行きで最適倍率でも最大14.16%の誤差 |
| 88 | [ネオン管の埋没](experiments/simulation/88-tube-clearance/note.md) | 管中心が外なら十分か | A + D + E | 理想側面の埋没率を検算し、波のある水面と店舗をFHD描画 |
| 88 | [二灯の汚れと照度](experiments/led/88-aging-spread/note.md) | 合計光束で分布も合うか | A + B + D + E | 実測光束を使った仮想配置で最大約2.06%の差 |
| 88 | [画角と散乱幅](experiments/vision/88-glare-field/note.md) | 散乱半径を固定できるか | A + D + E | 仮想角半径を画面端で過小評価 |
| 87 | [ネオンと濡れ路面の反射](experiments/simulation/87-wet-reflection/note.md) | 路面に映るネオンと角度別反射をどう扱うか | A + C + D + E | CC0材質・夜景と仮定の水たまりをFHD描画、点灯消灯と標本誤差を比較 |
| 87 | [個体別の汚れと経年](experiments/led/87-population-aging/note.md) | 複数器具の洗浄前後を共通倍率で推定できるか | B + D + E | 別群の器具に共通倍率を適用すると誤差、経年と個体差は交絡 |
| 87 | [波長依存の仮想散乱](experiments/vision/87-eye-response/note.md) | 色変換後の散乱で分光散乱を再現できるか | A + C + D + E | 変換前同色でも波長依存散乱後は周辺色が異なる反例 |
| 86 | [HDR紙面と照度測定](experiments/simulation/86-hdr-paper/note.md) | 測定照度を入力した紙面描画は複数視点の実写輝度と合うか | A + B + C + D + E | 教室の紙面34点のHDRと照度計を照合、全室再現ではない |
| 86 | [画角外の光と仮想散乱](experiments/vision/86-eye-response/note.md) | 光源を切り出してから散乱を適用できるか | A + B + C + D + E | 画角外の光源が画角内へ散乱する反例、人眼実測ではない |
| 86 | [一灯の経年と照度](experiments/led/86-aging-variation/note.md) | 全光束倍率と直線補間で経年時の一点照度を予測できるか | B + D + E | 一器具の球測光とスポット時系列で比較、個体差分布は未検証 |
| 86 | [屋外ネオンサイン試作](renderer/outdoor_neon86_README.md) | 公開相対SPDと仮定の管で屋外の反射を描けるか | C + E | 別シーンでFHD描画、器具・路面・絶対光束は仮定 |
| 85 | [実測パネルと複合照明の収束](experiments/simulation/85-panel-convergence/note.md) | 同一器具の近接照度と有限面を比較できるか | A + C + E | 別器具の測定24点に対し仮定の有限面と点を比較し、複合光を独立seedで収束検査 |
| 85 | [発光円盤の仮想散乱](experiments/vision/85-eye-light/note.md) | 視線上の広がりある光を点で置けるか | A + C + D + E | 有限の仮想核では中心応答を点近似が過大評価する反例 |
| 84 | [近接場と実写測光・複合照明](experiments/simulation/84-nearfield-mixed/note.md) | 遠方配光から近接照度と実写の照度を検証できるか | A + C + D + E | 同じ遠方配光でも面内分布で近接照度が変化、別室HDR・照度計の実測ペアを検証 |
| 84 | [画素の立体角と眼前照度](experiments/vision/84-adaptation/note.md) | 広視野画素を等立体角に扱えるか | A + C + D + E | 緯度経度の重みを落とすと均一輝度例で眼前照度を約19%過小評価 |
| 83 | [実測LED配光と既存オフィス](experiments/simulation/83-measured-office/note.md) | 同じ光束でも配光は照度を変えるか | A + C + E | 同一LEDのIESとSPDを家具付き室内へ適用し、机上49点を等光束Lambertと比較 |
| 83 | [短い閃光と仮想順応](experiments/vision/83-viewing-adaptation/note.md) | フレーム中点標本は短い閃光を捉えられるか | A + B + D + E | 閃光位相で見落としと過大評価が生じ、既知の区間境界なら解析更新できる |
| 81 | [デバッグGPU高速化とPBR材質](experiments/simulation/81-debug-speed/note.md) | 第一反射を分けるとBSDF呼び出しと実時間は減るか | A + B + E | FHDで4〜6%短縮の小規模測定、丸め差と素材の粗さ・金属度を検証 |
| 81 | [局所順応と露出](experiments/vision/81-eye-effect/note.md) | 局所正規化は全画面倍率で置き換えられるか | A + B + D + E | 仮想モデルでは局所利得が異なり、定数露出倍のフィルター結果は共有可能 |
| 80 | [発光体別の拡散デバッグ](experiments/simulation/80-emitter-debug/note.md) | 光源別かつ第一面の拡散反射を足し戻せるか | A + B + C + E | 個別光源と第一面のBSDF成分を分け、有限標本の合成と時間を検証 |
| 80 | [仮想順応と輝度履歴](experiments/vision/80-eye-effect/note.md) | 同じ平均輝度なら順応状態も同じか | A + B + D + E | 仮想単一時定数モデルでは履歴の順序で状態が変わる |
| 79 | [GPU標本化とCPUキャッシュ](experiments/simulation/79-gpu-efficiency/note.md) | 同じ標本数のノイズと形状変換の再利用はどう変わるか | B + C + E | FHDで多重ジッターの画素別標準誤差、CPU準備と描画時間を別々に測定 |
| 79 | [時間相関と仮想視覚積分](experiments/vision/79-eye-effect/note.md) | 時間平均は相関ノイズを独立ノイズと同じだけ減らすか | A + B + C + D + E | 仮想モデルで相関が強いと有効フレーム数が減る |
| 79 | [自己吸収管の標本化](experiments/neon/79-neon/note.md) | 管の中心寄りの提案分布は常に有利か | C + D + E | 薄い管では有効だが厚い管では分散が増える反例 |
| 78 | [蛍光灯と卓上灯の複合照明](experiments/simulation/78-mixed-light/note.md) | 別光源の線形合成と同時描画は一致するか | A + C + D + E | 未処理の線形画像で照合、卓上光のノイズと表示圧縮を分離 |
| 78 | [複合光と色順応](experiments/vision/78-eye-effect/note.md) | 各光源を別々に白合わせしてよいか | A + D + E | 共通ゲインは加算と交換可、別白合わせは仮想位置差を失う |
| 78 | [黒体XYZの逆温度補間](experiments/incandescent/78-incandescent/note.md) | 理想黒体の温度別XYZ表をどう補間するか | A + E | 仮定の表内で線形温度の最大Y誤差14.322%に対し逆温度log補間0.0872% |
| 77 | [光幕と表示圧縮の順序](experiments/vision/77-eye-effect/note.md) | 散乱と輝度圧縮は順序交換できるか | A + D + E | 仮想例で隣画素0.668435013対0.197504456、露出は線形散乱と交換可 |
| 77 | [蛍光管の温度分布](experiments/fluorescent/77-fluorescent/note.md) | 温度の平均だけで混合した蛍光管SPDを表せるか | A + D + E | 実測温度別SPDの仮想5/35°C混合に20°C一定は照度+28.653434843% |
| 76 | [管のむらと等価光幕](experiments/vision/76-eye-effect/note.md) | 眼面照度を揃えた管の端を暗くすると光幕は変わるか | A + B + D + E | 仮想管の方向により+7.118246135%・−43.570862868% |
| 76 | [LEDの位置別スペクトル](experiments/led/76-led/note.md) | 素子別SPDの平均化は近接点の色を保存するか | A + D + E | 仮定例の片素子直下0.2 mでΔu′v′ 0.085267121 |
| 75 | [管の等価光幕](experiments/vision/75-eye-effect/note.md) | 長い光源を中心点で置けるか | A + B + E | 仮定例で中心点の誤差は向きにより+20.423777%・−73.051295% |
| 75 | [白熱体の時間平均](experiments/incandescent/75-thermal/note.md) | 平均温度の黒体は平均スペクトルに一致するか | A + D + E | 3000±300 Kの仮想例で平均Yは定温比+13.749171403% |
| 74 | [ネオン輝線の区間保存](experiments/neon/74-neon/note.md) | 区間放射束の保存で反射後の色も保存できるか | A + D + E | 仮想の狭い吸収で1 nm近似の反射後Yは+178.452624% |
| 74 | [一定輝度の色変動](experiments/vision/74-eye-effect/note.md) | Y一定なら色度変動を省けるか | A + B + D + E | 仮想応答の1 Hzで色度xの振幅幅0.199610122、Y変調ゼロ |
| 72 | [瞳孔と焦点ずれ](experiments/vision/72-eye-effect/note.md) | 瞳径と焦点ずれは点像をどう変えるか | A + C + E | 理想瞳0.25 Dで80%半径は3 mm 83.760913、8 mm 176.299022 arcsec |
| 73 | [蛍光体の光子と光束](experiments/fluorescent/73-fluorescent-study/note.md) | 光子配分と発光エネルギー・光束はどう違うか | A + E | 仮定の青寄り・暖色寄りで放射0.442104・0.383404 W、光束95.124767・161.047927 lm |
| 73 | [ネオンの不均一励起](experiments/neon/73-neon-study/note.md) | 励起条件の平均で線比を再現できるか | D + E | 仮の2領域で640/585 nm線比は一様平均比−49.578% |
| 71 | [中心周辺と空間周波数](experiments/vision/71-eye-effect/note.md) | 一様光幕は中心周辺応答と正規化にどう作用するか | A + B + D + E | 仮定した一様光幕は線形応答で消えるが正規化振幅を変える |
| 70 | [両眼の信号と共有雑音](experiments/vision/70-eye-effect/note.md) | 両眼の感度は常に√2倍になるか | A + B + C + D + E | 相関0.5の理想例で感度比1.154700538 |
| 69 | [光子数のゆらぎと背景・光幕](experiments/vision/69-eye-effect/note.md) | 光幕は平均差を変えずに計数SNRを変えるか | A + C + D + E | 理想計数モデルでは B=400、S=40 で V=0→400 のSNRは1.380131→0.987730 |
| 68 | [瞳孔内の入射位置と視感効率](experiments/vision/68-eye-effect/note.md) | 瞳孔面積比で視感効率を表せるか | A + B + C + D + E | 仮定モデルでは直径4→8 mmの実効比2.280253158 |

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
python experiments/discharge/08-mercury-lamp/check.py
python experiments/discharge/09-sodium-lamp/check.py
python experiments/fluorescent/10-fluorescent-forms/check.py
python experiments/led/11-led-forms/check.py
python experiments/discharge/12-metal-halide-lamp/check.py
python experiments/discharge/13-xenon-lamp/check.py
python experiments/discharge/14-gas-mantle-lamp/check.py
python experiments/combustion/15-candle-flame/check.py
python experiments/oled/16-oled-panel/check.py
python experiments/discharge/17-arc-lamp/check.py
python experiments/neon/18-neon-self-absorption-shape/check.py
python experiments/neon/19-neon-arg-hg-shape/check.py
python experiments/simulation/20-direct-light-3d/check.py
python experiments/simulation/21-occlusion-shadows/check.py
python experiments/incandescent/22-thermal-dimming/check.py
python experiments/simulation/23-time-flicker-3d/check.py
python experiments/simulation/24-interreflection-gi/check.py
python experiments/simulation/25-radiosity-multibounce/check.py
python experiments/simulation/26-render-3d/check.py
python experiments/simulation/27-monte-carlo-lighting/check.py
python experiments/incandescent/28-mains-flicker/check.py
python experiments/simulation/29-importance-sampling/check.py
python experiments/simulation/30-bounce-visibility/check.py
python experiments/fluorescent/31-ring-view-factor/check.py
python experiments/simulation/32-path-trace-rr/check.py
python experiments/led/33-led-beam-distribution/check.py
python experiments/simulation/34-gi-render/check.py
```
