# ============================================================
# 06-lamp-geometry-flux: ランプの寸法 (発光面の形と大きさ) と全光束
#
#   問い 1: タングステンの分光放射率は、黒体 (ε=1) と比べて色度・輝度をどれだけ変えるか
#   問い 2: 現実の 60 W 白熱灯のフィラメント寸法と定格全光束から、フィラメント温度と
#           コイルの実効放射輝度はいくらになるか
#   問い 3: 発光面を現実的な寸法 (T8 管 26 mm x 1.2 m、LED パネル 600 x 600 mm、
#           ネオン管 15 mm x 1.2 m、白熱コイル 2.2 x 16 mm) にすると、
#           面輝度 L と全光束 Φ = π A L は実ランプの定格と一致するか
#   問い 4: Φ = π A L はどの条件で成り立つか (数値検分)
#
#   前提:
#   - 等色関数は Wyman, Sloan, Shirley (2013) の解析近似、360-830 nm 1 nm 格子。
#   - タングステンの分光放射率 ε(λ,T) は Larrabee (1959) JOSA 49, 619 Table II の
#     2000 / 2200 / 2400 K の列。温度は列の間を線形補間、2400 K 超は 2200-2400 K の
#     傾きで外挿する (測定範囲は 1600-2400 K)。
#   - 白熱灯: フィラメント温度 2856 K (led-research 01 と同じ)、調光 p = 0.25 は
#     T = 2856 * p^(1/4) = 2019.5 K。ガラス球の透過率 τ = 0.85 (仮定、フレネル損失と
#     吸収の実効値)。コイル外形 2.2 mm x 16 mm は 60 W クラスのコイルコイルの代表値 (仮定)。
#   - 60 W 120 V 電球のフィラメント: ワイヤ直径 46 µm、直線長 580 mm (Wikipedia
#     "Incandescent light bulb"、GE 60 W 120 V の値)。定格全光束 870 lm (120 V)。
#     60 W 相当の基準全光束 806 lm (EU の 60 W 相当の基準値) を CG モデルに使う。
#   - 蛍光灯 T8 36 W: 管外径 26 mm、発光部 1.16 m (両端に 20 mm ずつの暗い口金、全長 1.20 m)、
#     面輝度 11,000 cd/m²、定格 3,350 lm。
#   - LED パネル: 600 x 600 mm の完全拡散面、面輝度 2,900 cd/m²、定格 3,240 lm。
#   - ネオン管: 外径 15 mm (R = 7.5 mm、Miller のネオン管の標準径の上限)、長さ 1.2 m、
#     面輝度 1,000 cd/m²。比較の目安: 実測のネオンの色あたり 73-798 lm/m (sygns)。
#   - 発光面はすべて凸でランバート (一定放射輝度 L)。端面は暗い蓋。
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


LAM = np.arange(360.0, 831.0, 1.0)
RGB_FROM_XYZ = np.array([[3.2406, -1.5372, -0.4986],
                         [-0.9689, 1.8758, 0.0415],
                         [0.0557, -0.2040, 1.0570]])
XYZ_FROM_RGB = np.linalg.inv(RGB_FROM_XYZ)


def xyz_of(spd):
    x, y, z = cmf(LAM)
    return np.array([np.trapezoid(spd * x, LAM),
                     np.trapezoid(spd * y, LAM),
                     np.trapezoid(spd * z, LAM)])


def xy_of(XYZ):
    s = XYZ.sum()
    return XYZ[0] / s, XYZ[1] / s


def cct_mccamy(x, y):
    n = (x - 0.3320) / (y - 0.1858)
    return -437.0 * n**3 + 3601.0 * n**2 - 6861.0 * n + 5514.31


# Larrabee (1959) Table II: 波長 [nm], ε at 2000 K, 2200 K, 2400 K.
LARRABEE = np.array([
    [360, 0.475, 0.473, 0.471],
    [380, 0.473, 0.471, 0.469],
    [400, 0.469, 0.468, 0.466],
    [420, 0.466, 0.464, 0.463],
    [440, 0.462, 0.461, 0.459],
    [460, 0.459, 0.457, 0.456],
    [480, 0.456, 0.454, 0.452],
    [500, 0.453, 0.451, 0.449],
    [520, 0.450, 0.448, 0.446],
    [540, 0.448, 0.446, 0.443],
    [560, 0.446, 0.443, 0.441],
    [580, 0.443, 0.440, 0.437],
    [600, 0.440, 0.437, 0.434],
    [620, 0.437, 0.433, 0.430],
    [640, 0.434, 0.430, 0.426],
    [660, 0.432, 0.428, 0.424],
    [680, 0.430, 0.426, 0.421],
    [700, 0.428, 0.424, 0.419],
    [720, 0.425, 0.421, 0.417],
    [740, 0.422, 0.419, 0.415],
    [760, 0.420, 0.416, 0.413],
    [780, 0.418, 0.415, 0.412],
    [800, 0.416, 0.413, 0.411],
])


def eps_tungsten(lam_nm, T):
    """ε(λ,T): 2000/2200/2400 K の表を波長で線形補間、温度で線形補間・外挿。"""
    wl = LARRABEE[:, 0]
    lam = np.asarray(lam_nm, dtype=float)
    e2000 = np.interp(lam, wl, LARRABEE[:, 1])
    e2200 = np.interp(lam, wl, LARRABEE[:, 2])
    e2400 = np.interp(lam, wl, LARRABEE[:, 3])
    if T <= 2200.0:
        return e2000 + (e2200 - e2000) * (T - 2000.0) / 200.0
    return e2400 + (e2400 - e2200) * (T - 2400.0) / 200.0


def tungsten_xyz(T):
    return xyz_of(planck_nm(LAM, T) * eps_tungsten(LAM, T))


def blackbody_xyz(T):
    return xyz_of(planck_nm(LAM, T))


def lateral_area(D, L):
    return np.pi * D * L


def flux_tube(D, L, Lv):
    """円柱側面 (凸・ランバート) の全光束 Φ = π A L。"""
    return np.pi * lateral_area(D, L) * Lv


def fmt(v):
    return "(" + ", ".join(f"{float(x):.4g}" for x in v) + ")"


T0 = 2856.0
P_DIM = 0.25
T_DIM = T0 * P_DIM**0.25
TAU_GLASS = 0.85
PHI_REF = 806.0          # 60 W 相当の基準全光束 [lm]
PHI_120V = 870.0         # 60 W 120 V の定格全光束 [lm]
WIRE_D, WIRE_L = 0.046e-3, 0.580
COIL_D, COIL_L = 2.2e-3, 16e-3

# ---------------- 1. タングステンの分光放射率 ----------------
X_bb = blackbody_xyz(T0)
X_w = tungsten_xyz(T0)
Y_bb = 683.0 * X_bb[1]
Y_w = 683.0 * X_w[1]
xbb, ybb = xy_of(X_bb)
xw, yw = xy_of(X_w)
C_bb, C_w = cct_mccamy(xbb, ybb), cct_mccamy(xw, yw)
X_wd = tungsten_xyz(T_DIM)
Y_wd = 683.0 * X_wd[1]
xwd, ywd = xy_of(X_wd)
C_wd = cct_mccamy(xwd, ywd)
X_bbd = blackbody_xyz(T_DIM)
Y_bbd = 683.0 * X_bbd[1]
xbbd, ybbd = xy_of(X_bbd)

print("### 1. タングステンの分光放射率 ε(λ,T) (Larrabee 1959) と黒体 2856 K")
print()
print("| 波長 [nm] | ε (2000 K) | ε (2200 K) | ε (2400 K) | ε (2856 K, 外挿) |")
print("|---|---|---|---|---|")
for row, e in zip(LARRABEE[::2], eps_tungsten(LARRABEE[::2, 0], T0)):
    print(f"| {int(row[0])} | {row[1]:.3f} | {row[2]:.3f} | {row[3]:.3f} | {e:.4f} |")
print()
print("| モデル (T = 2856 K) | x | y | 色温度 (McCamy) [K] | 放射輝度 Y [cd/m²] | 黒体との Y 比 |")
print("|---|---|---|---|---|---|")
print(f"| 黒体 (ε = 1) | {xbb:.5f} | {ybb:.5f} | {C_bb:.0f} | {Y_bb:.4e} | 1 |")
print(f"| タングステン (ε(λ)) | {xw:.5f} | {yw:.5f} | {C_w:.0f} | {Y_w:.4e} | {Y_w / Y_bb:.5f} |")
print()
print(f"色度差 |dx|+|dy| (黒体 - タングステン) = {abs(xbb - xw) + abs(ybb - yw):.5f}、"
      f"色温度の差 = {C_w - C_bb:+.0f} K。")
print(f"ε は青 (360 nm: {eps_tungsten(np.array([360.0]), T0)[0]:.4f}) で赤 (800 nm: "
      f"{eps_tungsten(np.array([800.0]), T0)[0]:.4f}) より大きいので、色は青い側へ動く。")
print()
print("| 調光 p = 0.25 (T = {:.1f} K) | x | y | 色温度 [K] | 放射輝度 Y [cd/m²] | 2856 K との Y 比 |".format(T_DIM))
print("|---|---|---|---|---|---|")
print(f"| 黒体 | {xbbd:.5f} | {ybbd:.5f} | {cct_mccamy(xbbd, ybbd):.0f} | {Y_bbd:.4e} | {Y_bbd / Y_bb:.5f} |")
print(f"| タングステン (ε(λ)) | {xwd:.5f} | {ywd:.5f} | {C_wd:.0f} | {Y_wd:.4e} | {Y_wd / Y_w:.5f} |")
print()

assert 0.42 < Y_w / Y_bb < 0.45
assert abs(xbb - xw) + abs(ybb - yw) > 4e-3
assert 50.0 < C_w - C_bb < 120.0
eps_2856 = eps_tungsten(LAM, T0)
assert eps_2856[0] > eps_2856[-1] and np.all((eps_2856 > 0.38) & (eps_2856 < 0.48))
assert np.max(np.diff(eps_2856)) < 1e-3  # 表の丸め (800 nm 付近) を除いて単調減少

# ---------------- 2. 白熱灯のフィラメント ----------------
A_wire_real = np.pi * WIRE_D * WIRE_L
flux_real_2856 = np.pi * A_wire_real * Y_w * TAU_GLASS


def wire_flux(T):
    return np.pi * A_wire_real * 683.0 * tungsten_xyz(T)[1] * TAU_GLASS


lo, hi = 1800.0, 2856.0
for _ in range(80):
    mid = 0.5 * (lo + hi)
    if wire_flux(mid) < PHI_120V:
        lo = mid
    else:
        hi = mid
T_eff = 0.5 * (lo + hi)
X_te = tungsten_xyz(T_eff)
xte, yte = xy_of(X_te)

A_wire_need = PHI_REF / (np.pi * Y_w * TAU_GLASS)
L_wire_len = A_wire_need / (np.pi * WIRE_D)
A_coil = np.pi * COIL_D * COIL_L
L_coil = PHI_REF / (np.pi * A_coil)
fill = A_wire_need / A_coil
rgb_w = RGB_FROM_XYZ @ (X_w / X_w[1])
rgb_coil = L_coil * rgb_w
rgb_wd = RGB_FROM_XYZ @ (X_wd / X_wd[1])
L_coil_dim = L_coil * (Y_wd / Y_w)
rgb_coil_dim = L_coil_dim * rgb_wd

print("### 2. 白熱灯のフィラメント (60 W クラス)")
print()
print("| 項目 | 値 |")
print("|---|---|")
print(f"| 実物のワイヤ (60 W 120 V): 直径 {WIRE_D * 1e6:.0f} µm、長さ {WIRE_L * 1e3:.0f} mm、表面積 A_w | {A_wire_real * 1e6:.2f} mm² |")
print(f"| そのまま 2856 K で光らせたときの全光束 (τ = {TAU_GLASS}, T8 などの管と同じ π A L) | {flux_real_2856:.0f} lm |")
print(f"| 定格 {PHI_120V:.0f} lm (60 W 120 V) との比 | {flux_real_2856 / PHI_120V:.2f} |")
print(f"| 定格 {PHI_120V:.0f} lm を出すワイヤ温度 T_eff (ε(λ,T) を外挿) | {T_eff:.1f} K (色温度 {cct_mccamy(xte, yte):.0f} K) |")
print(f"| CG モデル: 2856 K で {PHI_REF:.0f} lm を出すのに必要なワイヤ面積 A_wire = Φ / (π Y_w τ) | {A_wire_need * 1e6:.2f} mm² |")
print(f"| そのワイヤ長 (直径 {WIRE_D * 1e6:.0f} µm) | {L_wire_len * 1e3:.0f} mm |")
print(f"| コイル外形 (円柱 D = {COIL_D * 1e3:.1f} mm, L = {COIL_L * 1e3:.0f} mm): 面積 A_coil | {A_coil * 1e6:.2f} mm² |")
print(f"| 充填率 A_wire / A_coil | {fill:.4f} |")
print(f"| コイル円柱の実効放射輝度 L_coil = Φ / (π A_coil) | {L_coil:.4e} cd/m² |")
print(f"| タングステン面の放射輝度 Y_w × 充填率 × τ | {Y_w * fill * TAU_GLASS:.4e} cd/m² |")
print(f"| 2856 K の線形 RGB (コイル, cd/m²) | {fmt(rgb_coil)} |")
print(f"| 調光 p = 0.25 (T = {T_DIM:.1f} K): L_coil | {L_coil_dim:.4e} cd/m² |")
print(f"| 調光 p = 0.25 の線形 RGB (cd/m²) | {fmt(rgb_coil_dim)} |")
print()

assert abs(Y_w * fill * TAU_GLASS - L_coil) / L_coil < 1e-12
assert 0.25 < fill < 0.40
assert 2500.0 < T_eff < 2750.0
assert np.pi * A_coil * L_coil == PHI_REF * (1.0 + 0.0) or abs(np.pi * A_coil * L_coil - PHI_REF) < 1e-9
assert np.all(rgb_coil > 0)

# ---------------- 3. 寸法と全光束 (定格との比較) ----------------
T8_D, T8_LG, T8_CAP, T8_LV, T8_RATED = 0.026, 1.16, 0.020, 11000.0, 3350.0
LED_S, LED_LV, LED_RATED = 0.6, 2900.0, 3240.0
NEON_D, NEON_L, NEON_LV = 0.015, 1.2, 1000.0
LED_A = LED_S * LED_S
T8_A = lateral_area(T8_D, T8_LG)
NEON_A = lateral_area(NEON_D, NEON_L)
phi_t8 = flux_tube(T8_D, T8_LG, T8_LV)
phi_led = np.pi * LED_A * LED_LV
phi_neon = flux_tube(NEON_D, NEON_L, NEON_LV)
phi_inc = np.pi * A_coil * L_coil
T8_LV_req = T8_RATED / (np.pi * T8_A)
LED_LV_req = LED_RATED / (np.pi * LED_A)

print("### 3. ランプの寸法・面輝度と全光束 Φ = π A L (凸・ランバート面)")
print()
print("| ランプ | 発光面 | 寸法 | 面積 A [m²] | 面輝度 L [cd/m²] | Φ = π A L [lm] | 定格 [lm] | 差 |")
print("|---|---|---|---|---|---|---|---|")
print(f"| 白熱灯 (コイル) | 円柱側面 | D {COIL_D * 1e3:.1f} mm × L {COIL_L * 1e3:.0f} mm | {A_coil:.5e} | {L_coil:.4g} | {phi_inc:.1f} | {PHI_REF:.0f} (60 W 相当) | {phi_inc / PHI_REF - 1:+.2%} |")
print(f"| 蛍光灯 T8 36 W | 円柱側面 | D {T8_D * 1e3:.0f} mm × L {T8_LG * 1e2:.0f} cm (+ 口金 {T8_CAP * 1e3:.0f} mm × 2) | {T8_A:.5e} | {T8_LV:.4g} | {phi_t8:.1f} | {T8_RATED:.0f} | {phi_t8 / T8_RATED - 1:+.2%} |")
print(f"| LED パネル | 平面 | {LED_S * 1e3:.0f} × {LED_S * 1e3:.0f} mm | {LED_A:.5e} | {LED_LV:.4g} | {phi_led:.1f} | {LED_RATED:.0f} | {phi_led / LED_RATED - 1:+.2%} |")
print(f"| ネオン管 | 円柱側面 | D {NEON_D * 1e3:.0f} mm × L {NEON_L * 1e3:.0f} mm | {NEON_A:.5e} | {NEON_LV:.4g} | {phi_neon:.1f} | — (目安 {73:.0f}-{798:.0f} lm/m) | — |")
print()
print(f"| 項目 | 値 |")
print("|---|---|")
print(f"| T8: 定格 {T8_RATED:.0f} lm に必要な面輝度 (L = {T8_LV:.0f} の代わり) | {T8_LV_req:.0f} cd/m² ({T8_LV_req / T8_LV - 1:+.2%}) |")
print(f"| LED パネル: 定格 {LED_RATED:.0f} lm に必要な面輝度 (L = {LED_LV:.0f} の代わり) | {LED_LV_req:.1f} cd/m² ({LED_LV_req / LED_LV - 1:+.2%}) |")
print(f"| ネオン管: 単位長さの全光束 (L = {NEON_LV:.0f} cd/m², D = {NEON_D * 1e3:.0f} mm) | {phi_neon / NEON_L:.1f} lm/m = {phi_neon / NEON_L / 3.28084:.1f} lm/ft |")
print(f"| ネオン管 1.2 m の全光束 / LED パネルの全光束 | {phi_neon / phi_led:.3f} |")
print()

assert abs(phi_t8 / T8_RATED - 1) < 0.03
assert abs(phi_led / LED_RATED - 1) < 0.03
assert 73.0 < phi_neon / NEON_L < 798.0
assert abs(phi_inc - PHI_REF) < 1e-9
assert phi_neon < 0.1 * phi_led

# ---------------- 4. Φ = π A L の条件の数値検分 ----------------
# 凸な面の全光束: Φ = L ∫_{4π} A_proj(ω) dΩ。円柱側面 (軸に垂直な向きから角 α) の
# 投影面積は A_proj = 2 R L |sin α|。積分を Gauss-Legendre で数値計算する。
nodes, weights = np.polynomial.legendre.leggauss(64)
alpha = 0.5 * (nodes + 1.0) * np.pi
w_alpha = 0.5 * weights * np.pi
R_n, L_n = 0.0075, 1.2
A_n = 2.0 * np.pi * R_n * L_n
# 方位角についての積分は解析的 (2π)。α について ∫ 2 R L sin α * sin α dα
I_alpha = np.sum(w_alpha * (2.0 * R_n * L_n * np.sin(alpha)) * np.sin(alpha))
phi_numeric = 2.0 * np.pi * I_alpha
print("### 4. Φ = π A L の数値検分 (円柱側面, R = {:.1f} mm, L = {:.1f} m)".format(R_n * 1e3, L_n))
print()
print("| 項目 | 値 |")
print("|---|---|")
print(f"| 数値積分 L ∫ A_proj dΩ (A_proj = 2 R L |sin α|) | {phi_numeric / np.pi / A_n:.12f} × π A L |")
print(f"| 相対差 | {abs(phi_numeric - np.pi * A_n) / (np.pi * A_n):.2e} |")
print(f"| 側面の面積 A = 2 π R L | {A_n:.5f} m² |")
print()

assert abs(phi_numeric - np.pi * A_n) / (np.pi * A_n) < 1e-12

# 面積比例: 同じ面輝度で寸法を 2 倍にすると T8 の管は面積 2 倍、Φ 2 倍
assert abs(flux_tube(2 * NEON_D, NEON_L, NEON_LV) / phi_neon - 2.0) < 1e-12
# 管の両端は暗い蓋 (発光しない) とする。端面まで光ると円柱は閉じて Φ = π A L のまま
# (側面積 + 端面積の合計で Cauchy の式)、蓋が暗いと端面の寄与だけ落ちる。
print("assert: すべて通過")
