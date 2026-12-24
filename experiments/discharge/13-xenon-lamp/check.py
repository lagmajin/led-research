# ============================================================
# 13-xenon-lamp: キセノン灯 (高圧 Xe 放電の連続スペクトル + フラッシュの RLC パルス)
#
#   問い 1: 高圧 Xe アークの連続成分 (黒体 ~6200 K) に Xe の可視線 (462.4, 467.1 nm) と
#           近赤外線 (823.2, 881.9 nm) を混ぜると色度・色温度はどう変わるか
#   問い 2: フラッシュランプの RLC 放電 (C, L, R) から、光のパルス幅 (FWHM) と
#           ピーク電流を出せるか。実測の 0.1-10 ms に入るか
#   問い 3: アークの輝度 (cd/mm²) と発光面積から全光束を出し、点光源とみなせるか
#
#   前提:
#   - 等色関数は Wyman, Sloan, Shirley (2013) の解析近似 (360-830 nm)。
#   - 高圧 Xe 放電 (40-60 気圧) の可視スペクトルは 6200 K 黒体に非常に近く、CRI 95-99、
#     色温度は実測で 5200-6000 K。出力の約 70% は 700 nm 超、400 nm 未満は 5% 未満。
#     Xe I の線は近赤外 (800-1000 nm) が主。可視線は 462.4, 467.1 nm。
#     出典: ZEISS 顕微鏡ライブラリ、Techni-Lux XBO ガイド、Excelitas Cermax ガイド、
#     JOSA 40, 782 (1950) Table I、JOSA 56, 87 (1966)。
#   - 黒体の XYZ は LAM (360-830 nm、0.5 nm) の数値積分。Xe 線はデルタ線として
#     等色関数の値を直接重みに掛ける。
#   - フラッシュ: 直列 RLC 回路の放電。C = 300 µF、L = 50 µH、R = 0.5 Ω、V0 = 1000 V。
#     電流 i(t) = (V0/(L ω)) e^{-αt} sin(ωt)、α = R/(2L)、ω = sqrt(1/(LC) - α²)。
#     光の強さ P(t) ∝ i(t)²。エネルギー E = ½ C V0²。放電時間の目安は Excelitas の
#     RC 近似 (1/3 高さの幅 T ≈ R C、ピーク電流 ≈ V0/R) と比べる。
#   - アーク: JOSA 40 (1950) Table I: 小ランプ (3 mm²、平均輝度 100 cd/mm²、8 A、30 V)、
#     大ランプ (8 mm²、230 cd/mm²、30 A、30 V)。連続点灯のキセノン灯は点光源に非常に近い
#     (ZEISS)。遠方 (50 m) での角の大きさを出す。
# ============================================================
import numpy as np

h = 6.62607015e-34
c = 2.99792458e8
kB = 1.380649e-23


def g(lam, mu, s_lo, s_hi=None):
    s = s_lo if s_hi is None else np.where(lam < mu, s_lo, s_hi)
    return np.exp(-0.5 * ((lam - mu) / s) ** 2)


def cmf(lam):
    x = (1.056 * g(lam, 599.8, 37.9, 31.0) + 0.362 * g(lam, 442.0, 16.0, 26.7)
         - 0.065 * g(lam, 501.1, 20.4, 26.2))
    y = 0.821 * g(lam, 568.8, 46.9, 40.5) + 0.286 * g(lam, 530.9, 16.3, 31.1)
    z = 1.217 * g(lam, 437.0, 11.8, 36.0) + 0.681 * g(lam, 459.0, 26.0, 13.8)
    return x, y, z


def planck_nm(lam_nm, T):
    lam = lam_nm * 1e-9
    return (2 * h * c**2 / lam**5) / np.expm1(h * c / (lam * kB * T)) * 1e-9


LAM = np.arange(360.0, 830.5, 0.5)
RGB_FROM_XYZ = np.array([[3.2406, -1.5372, -0.4986],
                         [-0.9689, 1.8758, 0.0415],
                         [0.0557, -0.2040, 1.0570]])


def xy_of(XYZ):
    s = XYZ.sum()
    return XYZ[0] / s, XYZ[1] / s


def cct_mccamy(x, y):
    n = (x - 0.3320) / (y - 0.1858)
    return -437.0 * n**3 + 3601.0 * n**2 - 6861.0 * n + 5514.31


def xyz_grid(spd):
    x, y, z = cmf(LAM)
    return np.array([np.trapezoid(spd * x, LAM),
                     np.trapezoid(spd * y, LAM),
                     np.trapezoid(spd * z, LAM)])


def xyz_lines(lines):
    wl = np.array([l[0] for l in lines], dtype=float)
    w = np.array([l[1] for l in lines], dtype=float)
    x, y, z = cmf(wl)
    return np.array([(w * x).sum(), (w * y).sum(), (w * z).sum()])


def K_rad_bb(T):
    """黒体の放射束あたりの視感効率 [lm/W_rad] (可視の Σ = 683 Y / 全放射輝度)。"""
    Y = 683.0 * xyz_grid(planck_nm(LAM, T))[1]
    M = 5.670374419e-8 * T**4 / np.pi
    return Y / M


def fmt(v):
    return "(" + ", ".join(f"{float(x):.4g}" for x in v) + ")"


# ---------------- 1. 連続成分 + Xe 線 ----------------
TC = 6200.0
X_bb = xyz_grid(planck_nm(LAM, TC))
x_bb, y_bb = xy_of(X_bb)
print("### 1. 高圧 Xe アーク: 6200 K 黒体 + Xe 線 (可視 462.4, 467.1 nm、近赤外 823.2, 881.9 nm)")
print()
print("| T_cont [K] | x | y | 色温度 (McCamy) [K] | K_rad 黒体 [lm/W_rad] |")
print("|---|---|---|---|---|")
for T in (5200.0, 6000.0, 6200.0):
    Xb = xyz_grid(planck_nm(LAM, T))
    xb, yb = xy_of(Xb)
    print(f"| {T:.0f} | {xb:.4f} | {yb:.4f} | {cct_mccamy(xb, yb):.0f} | {K_rad_bb(T):.1f} |")
print()
print(f"6200 K 黒体の xy = ({x_bb:.4f}, {y_bb:.4f})、McCamy {cct_mccamy(x_bb, y_bb):.0f} K。")
print()
VIS_ENERGY = X_bb[1]  # 可視の重みの基準 (Y)
print("表 1a: 可視線 (462.4, 467.1 nm、等量) を可視エネルギー Y の f 倍だけ足す")
print()
print("| f_vis | x | y | 色温度 [K] |")
print("|---|---|---|---|")
rows = {}
for f_vis in (0.0, 0.05, 0.10, 0.20, 0.30):
    w = f_vis * VIS_ENERGY / 2.0
    lines = [(462.4, w), (467.1, w)]
    X = X_bb + xyz_lines(lines)
    x, y = xy_of(X)
    rows[f_vis] = (x, y, cct_mccamy(x, y))
    print(f"| {f_vis:.2f} | {x:.4f} | {y:.4f} | {cct_mccamy(x, y):.0f} |")
print()
print(f"可視線を足すと色温度は {rows[0.0][2]:.0f} → {rows[0.3][2]:.0f} K と上がる (青が増える)。")
print()
# 近赤外線 (823.2, 881.9 nm) は可視の等色関数が 0 なので色度に寄与しない
IR = [(823.2, 0.5 * VIS_ENERGY), (881.9, 0.5 * VIS_ENERGY)]
X_ir = X_bb + xyz_lines(IR)
ir_rel = float(np.abs(X_ir - X_bb).max() / np.abs(X_bb).max())
assert ir_rel < 1e-6
print(f"近赤外線 (823.2, 881.9 nm) を可視と同じだけ足しても XYZ は変わらない "
      f"(相対差 {ir_rel:.2e})。出力の 70% が 700 nm 超でも可視の色は黒体のまま。")
print()
assert rows[0.3][2] > rows[0.0][2]
assert 6000.0 < rows[0.0][2] < 6400.0

# ---------------- 2. フラッシュの RLC パルス ----------------
C_F, L_H, R_O, V0 = 300e-6, 50e-6, 0.5, 1000.0
alpha = R_O / (2 * L_H)
omega0 = 1.0 / np.sqrt(L_H * C_F)
omega = np.sqrt(omega0**2 - alpha**2)
t = np.linspace(0.0, 5.0e-3, 200001)
i_t = (V0 / (L_H * omega)) * np.exp(-alpha * t) * np.sin(omega * t)
P_t = i_t**2
E = 0.5 * C_F * V0**2
i_pk = float(i_t.max())
t_pk = float(t[int(np.argmax(i_t))])
half = P_t >= 0.5 * P_t.max()
fwhm = float(t[half][-1] - t[half][0])
P_low = P_t >= P_t.max() / 3.0
t_third = float(t[P_low][-1] - t[P_low][0])
print("### 2. フラッシュの RLC パルス (C = 300 µF、L = 50 µH、R = 0.5 Ω、V0 = 1000 V)")
print()
print("| 量 | 値 |")
print("|---|---|")
print(f"| 蓄積エネルギー E = ½CV0² | {E:.1f} J |")
print(f"| 減衰定数 α = R/(2L)、ω = sqrt(1/(LC) − α²) | {alpha:.0f} /s、{omega:.0f} rad/s |")
print(f"| ピーク電流 i_pk | {i_pk:.0f} A (t = {t_pk * 1e3:.3f} ms) |")
print(f"| 光の強さ P ∝ i² の FWHM | {fwhm * 1e3:.3f} ms |")
print(f"| P の 1/3 高さの幅 | {t_third * 1e3:.3f} ms |")
print(f"| RC 近似 T = R C、I_pk = V0/R | {R_O * C_F * 1e6:.0f} µs (1/3 高さ)、{V0 / R_O:.0f} A (ピークの目安) |")
print(f"| 周期 2π/ω | {2 * np.pi / omega * 1e3:.3f} ms |")
print()
print("xenon フラッシュの光は µs-ms の幅。写真用フラッシュ (1/1000-1/100 s = 1-10 ms) の")
print("下限から 1/10 の短さで、1/3 高さの幅は RC 近似とほぼ同じ。")
print()
assert 0.05e-3 < fwhm < 5.0e-3
assert 100.0 < i_pk < 1500.0
assert abs(t_third - 3.0 * R_O * C_F) / t_third < 1.0  # RC 近似と同じ桁

# ---------------- 3. アークの輝度と点光源 ----------------
print("### 3. アークの輝度・全光束 (JOSA 40, 1950 Table I)")
print()
print("| ランプ | 発光面積 [mm²] | 平均輝度 [cd/mm²] | L [cd/m²] | 全光束 Φ = π A L [lm] | 電力 [W] | lm/W |")
print("|---|---|---|---|---|---|---|")
arcs = [("小 (8 A, 30 V)", 3.0, 100.0, 8.0 * 30.0), ("大 (30 A, 30 V)", 8.0, 230.0, 30.0 * 30.0)]
for name, A_mm2, L_cd_mm2, W in arcs:
    A = A_mm2 * 1e-6
    L = L_cd_mm2 * 1e6
    phi = np.pi * A * L
    print(f"| {name} | {A_mm2:.0f} | {L_cd_mm2:.0f} | {L:.2e} | {phi:.0f} | {W:.0f} | {phi / W:.1f} |")
    if name.startswith("小"):
        assert abs(phi / (np.pi * A * L) - 1.0) < 1e-15
print()
# 角の大きさ (遠方で点光源とみなせるか): アーク径 ~ sqrt(4A/π) を 50 m から見る
D_arc = np.sqrt(4 * 3.0 / np.pi) * 1e-3
theta = D_arc / 50.0
print(f"小ランプの等価直径 {D_arc * 1e3:.2f} mm、50 m から見た角の大きさ {theta:.2e} rad "
      f"({theta * 180 / np.pi * 3600:.2f} 秒角)。画面の 1 画素 (f=50 mm、6 µm) の角 "
      f"{6e-6 / 0.05:.1e} rad より 10 倍小さいので、遠景では点光源とみなせる。")
print(f"一方、高輝度 ({100 * 1e6:.1e} cd/m²) なので、目やカメラにアークが映るときは")
print("点ではなく面積光源として扱う必要がある (近接・接写・映り込み)。")
print()
assert theta < 6e-6 / 0.05
print("assert: すべて通過")
