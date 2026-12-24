# ============================================================
# 07-halogen-lamp: ハロゲンランプ (高温のタングステン + 石英バルブ)
#
#   問い 1: フィラメント温度を 2856 K から 3000 K (ハロゲン) に上げると、
#           タングステンの色度・輝度・視感効率 (lm/W_rad) はどれだけ変わるか
#   問い 2: 石英ガラスの透過率 (2 面のフレネル反射) は光をどれだけ減らすか
#   問い 3: 同じワイヤ・同じコイル外形で 3000 K にしたとき、全光束は何倍になるか。
#           60 W 相当 806 lm、石英バルブで必要なワイヤ面積とコイルの色はいくらか
#   問い 4: 石英ガラスの透過窓 (0.2-2.5 µm) と 3000 K の放射の関係から、
#           ハロゲンサイクルのバルブ壁温度の条件 (250-550 °C) はどこから来るか
#
#   前提:
#   - 等色関数は Wyman, Sloan, Shirley (2013) の解析近似、360-830 nm 1 nm 格子。
#   - タングステンの分光放射率 ε(λ,T) は Larrabee (1959) JOSA 49, 619 Table II
#     (2000/2200/2400 K)。温度は線形外挿 (2400 K 超)。2856 K は 06 と同じ値。
#   - 全放射率 ε_tot(T) は Forsythe & Worthing (1945) JOSA 35, 108 Table I の
#     2800 K: 0.321、2900 K: 0.329、3000 K: 0.334、3200 K: 0.341 (線形補間)。
#   - 石英ガラス (溶融石英) の屈折率 n = 1.4585 (589 nm)。吸収は無視する。
#     2 面の多重反射を入れた垂直透過率 T = (1 - R) / (1 + R)、R = ((n-1)/(n+1))^2。
#   - 溶融石英の透過窓は 0.2-2.5 µm (UV 端 0.16-0.2 µm、IR 端 ~2.5-3 µm で吸収)。
#     0.2 µm より短い側と 2.5 µm より長い側は石英に吸収されるとみなす。
#   - ハロゲンサイクルの条件: バルブ壁温度が約 250 °C (523 K) 以上 (W とハロゲンが
#     気体のハロゲン化タングステンでいられる)。上限は約 550 °C (823 K、石英の失透・
#     不純物ガス)。出典: USHIO ハロゲン技術資料、Philips Lighting Hardware、rp-photonics。
#   - 実ランプの視感効率: 白熱電球 60 W (230 V) 806 lm = 13.4 lm/W、ハロゲン 60 W
#     (230 V) 約 16 lm/W (rp-photonics)、12 V ハロゲンはこれより高い (15-25 lm/W)。
#     これは電気入力あたりで、モデルの K (放射束あたり) とは損失の分だけ違う。
# ============================================================
import numpy as np

h = 6.62607015e-34
c = 2.99792458e8
kB = 1.380649e-23
sigma = 5.670374419e-8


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
    [360, 0.475, 0.473, 0.471], [380, 0.473, 0.471, 0.469], [400, 0.469, 0.468, 0.466],
    [420, 0.466, 0.464, 0.463], [440, 0.462, 0.461, 0.459], [460, 0.459, 0.457, 0.456],
    [480, 0.456, 0.454, 0.452], [500, 0.453, 0.451, 0.449], [520, 0.450, 0.448, 0.446],
    [540, 0.448, 0.446, 0.443], [560, 0.446, 0.443, 0.441], [580, 0.443, 0.440, 0.437],
    [600, 0.440, 0.437, 0.434], [620, 0.437, 0.433, 0.430], [640, 0.434, 0.430, 0.426],
    [660, 0.432, 0.428, 0.424], [680, 0.430, 0.426, 0.421], [700, 0.428, 0.424, 0.419],
    [720, 0.425, 0.421, 0.417], [740, 0.422, 0.419, 0.415], [760, 0.420, 0.416, 0.413],
    [780, 0.418, 0.415, 0.412], [800, 0.416, 0.413, 0.411],
])


def eps_tungsten(lam_nm, T):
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


# 全放射率 ε_tot(T) (Forsythe & Worthing 1945, JOSA 35, 108, Table I)
EPS_TOT_T = np.array([2800.0, 2900.0, 3000.0, 3200.0])
EPS_TOT_V = np.array([0.321, 0.329, 0.334, 0.341])


def eps_total(T):
    return float(np.interp(T, EPS_TOT_T, EPS_TOT_V))


def efficacy_of_radiation(T):
    """K(T) = Y_w / (ε_tot σ T^4 / π) [lm/W_rad] (放射束あたりの視感効率)。"""
    Y = 683.0 * tungsten_xyz(T)[1]
    M = eps_total(T) * sigma * T**4 / np.pi
    return Y, Y / M


def fmt(v):
    return "(" + ", ".join(f"{float(x):.4g}" for x in v) + ")"


T_REF = 2856.0
PHI_REF = 806.0          # 60 W 相当 (06)
TAU_BULB = 0.85          # 06 のガラス球の透過率 (仮定)
COIL_D, COIL_L = 2.2e-3, 16e-3
WIRE_D = 0.046e-3
A_COIL = np.pi * COIL_D * COIL_L

# ---------------- 1. 温度と色・視感効率 ----------------
Y_REF, K_REF = efficacy_of_radiation(T_REF)
print("### 1. フィラメント温度とタングステンの色・視感効率 (ε(λ,T) は 2400 K 超を外挿)")
print()
print("| T [K] | x | y | 色温度 (McCamy) [K] | Y_w [cd/m²] | Y_w / Y_w(2856) | ε_tot | K [lm/W_rad] | K / K(2856) |")
print("|---|---|---|---|---|---|---|---|---|")
rows = {}
for T in (2856.0, 2900.0, 3000.0, 3100.0):
    X = tungsten_xyz(T)
    x, y = xy_of(X)
    Y, K = efficacy_of_radiation(T)
    rows[T] = (x, y, cct_mccamy(x, y), Y, K)
    print(f"| {T:.0f} | {x:.5f} | {y:.5f} | {cct_mccamy(x, y):.0f} | {Y:.4e} | {Y / Y_REF:.4f} | "
          f"{eps_total(T):.4f} | {K:.2f} | {K / K_REF:.4f} |")
print()
x3, y3, c3, Y3, K3 = rows[3000.0]
print(f"2856 → 3000 K: 色度差 |dx|+|dy| = {abs(x3 - rows[T_REF][0]) + abs(y3 - rows[T_REF][1]):.5f}、"
      f"色温度 +{c3 - rows[T_REF][2]:.0f} K、Y_w × {Y3 / Y_REF:.3f}、K × {K3 / K_REF:.3f}。")
print("実ランプの視感効率 (電気入力あたり): 白熱電球 60 W 806 lm = 13.4 lm/W、"
      "ハロゲン 60 W (230 V) 約 16 lm/W (比 1.19)。")
print()
assert rows[T_REF][2] < rows[2900.0][2] < rows[3000.0][2] < rows[3100.0][2]
assert 1.15 < K3 / K_REF < 1.4
assert 1.45 < Y3 / Y_REF < 1.60

# ---------------- 2. 石英ガラスの透過率 ----------------
print("### 2. バルブ材の透過率 (2 面のフレネル反射、吸収なし)")
print()
print("| バルブ材 | 屈折率 n (589 nm) | 片面反射 R | 2 面透過率 T = (1-R)/(1+R) | 06 の仮定 |")
print("|---|---|---|---|---|")
for name, n, assumed in (("石英ガラス (溶融石英)", 1.4585, "—"),
                         ("ソーダ石灰ガラス (白熱電球)", 1.52, "0.85 (吸収・端の損失を含む)")):
    R = ((n - 1.0) / (n + 1.0)) ** 2
    T = (1.0 - R) / (1.0 + R)
    rows.setdefault("glass", {})[name] = (R, T)
    print(f"| {name} | {n:.4f} | {R:.4f} | {T:.4f} | {assumed} |")
print()
n_q = 1.4585
R_q = ((n_q - 1.0) / (n_q + 1.0)) ** 2
T_q = (1.0 - R_q) / (1.0 + R_q)
n_s = 1.52
T_s = (1.0 - ((n_s - 1.0) / (n_s + 1.0)) ** 2) / (1.0 + ((n_s - 1.0) / (n_s + 1.0)) ** 2)
print(f"石英はソーダ石灰より透過率が高い ({T_q:.3f} vs {T_s:.3f})。06 の τ = 0.85 より"
      f" {T_q / TAU_BULB - 1:+.1%} 高い。")
print()
assert 0.92 < T_q < 0.94 and T_q > T_s

# ---------------- 3. コイルと全光束 (60 W 相当 806 lm) ----------------
A_wire_ref = PHI_REF / (np.pi * Y_REF * TAU_BULB)
A_wire_3000 = PHI_REF / (np.pi * Y3 * T_q)
flux_same_area = np.pi * A_wire_ref * Y3 * T_q
L_coil = PHI_REF / (np.pi * A_COIL)
rgb_3000 = L_coil * (RGB_FROM_XYZ @ (tungsten_xyz(3000.0) / tungsten_xyz(3000.0)[1]))
rgb_2856 = L_coil * (RGB_FROM_XYZ @ (tungsten_xyz(T_REF) / tungsten_xyz(T_REF)[1]))
print("### 3. コイル (D 2.2 mm × 16 mm) と全光束 806 lm、石英バルブ (τ = {:.4f})".format(T_q))
print()
print("| 項目 | 白熱電球 2856 K (06) | ハロゲン 3000 K |")
print("|---|---|---|")
print(f"| バルブ透過率 τ | {TAU_BULB:.2f} | {T_q:.4f} |")
print(f"| 806 lm に必要なワイヤ面積 A_wire = Φ / (π Y_w τ) | {A_wire_ref * 1e6:.2f} mm² | {A_wire_3000 * 1e6:.2f} mm² |")
print(f"| そのワイヤ長 (直径 46 µm) | {A_wire_ref / (np.pi * WIRE_D) * 1e3:.0f} mm | {A_wire_3000 / (np.pi * WIRE_D) * 1e3:.0f} mm |")
print(f"| コイル充填率 A_wire / A_coil (A_coil = {A_COIL * 1e6:.2f} mm²) | {A_wire_ref / A_COIL:.4f} | {A_wire_3000 / A_COIL:.4f} |")
print(f"| 同じワイヤ面積 ({A_wire_ref * 1e6:.2f} mm²) で光らせた全光束 | {PHI_REF:.1f} lm | {flux_same_area:.1f} lm (× {flux_same_area / PHI_REF:.3f}) |")
print(f"| コイル実効放射輝度 L_coil = Φ / (π A_coil) | {L_coil:.4e} cd/m² | {L_coil:.4e} cd/m² |")
print(f"| 線形 RGB (コイル, cd/m²) | {fmt(rgb_2856)} | {fmt(rgb_3000)} |")
print()
print(f"同じ灯具 (コイル外形・全光束 806 lm) なら L_coil は同じ {L_coil:.4e} cd/m² で、"
      f"色だけが 2856 K から 3000 K に変わる。必要なワイヤ面積は {A_wire_3000 / A_wire_ref:.2f} 倍に減る"
      f" (コイルの巻き数を減らすか、充填率を下げる)。")
print()
assert 1.6 < flux_same_area / PHI_REF < 2.3
assert A_wire_3000 < A_wire_ref
assert abs(np.pi * A_COIL * L_coil - PHI_REF) < 1e-9
assert np.all(rgb_3000 > 0) and rgb_3000[2] / rgb_3000[0] > rgb_2856[2] / rgb_2856[0]

# ---------------- 4. 石英の透過窓と壁温度の条件 ----------------
lam_um = np.logspace(-2, 3, 40001)  # 0.01 µm - 1 mm [µm]
lam_m = lam_um * 1e-6


def planck_um(lam_um, T):
    lam = lam_um * 1e-6
    return (2 * h * c**2 / lam**5) / np.expm1(h * c / (lam * kB * T)) * 1e-6


def frac_between(T, lo_um, hi_um):
    B = planck_um(lam_um, T)
    tot = np.trapezoid(B, lam_um)
    sel = (lam_um >= lo_um) & (lam_um <= hi_um)
    return float(np.trapezoid(B[sel], lam_um[sel]) / tot)


print("### 4. 黒体放射の帯域別の割合 (石英の透過窓 0.2-2.5 µm)")
print()
print("| T [K] | 可視 (0.38-0.78 µm) | 石英の窓 (0.2-2.5 µm) | 石英が吸収する側 (> 2.5 µm) | UV (< 0.2 µm) |")
print("|---|---|---|---|---|")
for T in (2856.0, 3000.0):
    print(f"| {T:.0f} | {frac_between(T, 0.38, 0.78):.4f} | {frac_between(T, 0.2, 2.5):.4f} | "
          f"{frac_between(T, 2.5, 1000.0):.4f} | {frac_between(T, 0.001, 0.2):.4f} |")
f_vis = frac_between(3000.0, 0.38, 0.78)
f_win = frac_between(3000.0, 0.2, 2.5)
f_ir = frac_between(3000.0, 2.5, 1000.0)
print()
print(f"3000 K では放射の {f_win:.1%} が石英の窓を通り抜け、石英の壁が吸収するのは"
      f" 2.5 µm より長い {f_ir:.1%} (とガスからの対流) だけ。壁を 523-823 K に保つには"
      f" 小さなバルブで面積あたりの入力を大きくする。")
print(f"可視は {f_vis:.1%} (01 の 2856 K は {frac_between(2856.0, 0.38, 0.78):.1%})。")
print()
assert 0.70 < f_win < 0.85
assert 0.15 < f_ir < 0.30
assert 0.09 < f_vis < 0.14
print("assert: すべて通過")
