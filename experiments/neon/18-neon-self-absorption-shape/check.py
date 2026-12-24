# ============================================================
# 18-neon-self-absorption-shape: ネオンの自己吸収と折れ管 (L 字) の配光
#
#   問い 1: ネオンの可視輝線 (2p → 1s) の下準位の密度差で自己吸収を入れると、
#           強い 1s5 終端の線 (588.2, 614.3, 640.2 nm など) は抑えられ、色はどう動くか
#   問い 2: 同じ全光束の直管と L 字管 (折れ管) で、床面の照度分布はどう違うか
#
#   前提:
#   - 等色関数は Wyman, Sloan, Shirley (2013) の解析近似 (360-830 nm)。
#   - Ne I の可視線 26 本 (NIST ASD の A_ki, E_k, J_k、05 と同じデータの抜粋) を使う。
#     光学的に薄いときの重みは 05 と同じ I ∝ (2J+1) A_ki exp(-E_k/kT_exc)/λ、
#     kT_exc = 0.2 eV。
#   - 下準位の帰属は NIST ASD (Paschen 記法、OGE の表 ao-21-4154):
#       1s5 (134044 cm⁻¹、準安定): 588.19, 594.48, 597.55, 614.31, 621.73, 633.44,
#                                  640.22, 703.24 nm
#       1s3 (134461 cm⁻¹、準安定): 603.00, 607.43, 609.62, 612.85, 630.48, 638.30,
#                                  650.65, 724.52 nm
#       1s4 (134821 cm⁻¹、共鳴):   616.36, 626.65, 653.29, 743.89 nm
#       1s2 (135891 cm⁻¹、共鳴):   585.25, 659.90, 667.83, 671.70, 692.95, 717.39 nm
#   - 自己吸収: 一様な層で I = I0 (1 - e^-τ)/τ。τ_i = κ n_l w_i / w_max。
#     下準位の相対密度 n_l は準安定 (1s5, 1s3) が高く、共鳴 (1s4, 1s2) は放射の
#     閉じ込めで中程度と仮定: n(1s5) = 1.0, n(1s3) = 0.6, n(1s4) = 0.35, n(1s2) = 0.15。
#     κ は最も強い線 (588.19 nm) の光学深さの目安 (0-4)。
#     (この n_l は実測ではなく仮定。感度を κ で見る。)
#   - 折れ管: 直径 15 mm (R = 7.5 mm)、輝度 L = 5000 cd/m²、長さ 0.8 m。
#     直管 (x = -0.4..0.4 m) と L 字管 (x = 0..0.4 と y = 0..0.4 m) は同じ全光束
#     Φ = π A L = π (D × 0.8) L。
#   - 線光源モデル: E = (π L R / 2) ∫ h ds / (s² + h²)^(3/2) (04 の無限長の式
#     E = π L R / d と整合するように係数を合わせた。04 の円柱の厳密解と同じ形)。
# ============================================================
import numpy as np


def g(lam, mu, s_lo, s_hi=None):
    s = s_lo if s_hi is None else np.where(lam < mu, s_lo, s_hi)
    return np.exp(-0.5 * ((lam - mu) / s) ** 2)


def cmf(lam):
    x = (1.056 * g(lam, 599.8, 37.9, 31.0) + 0.362 * g(lam, 442.0, 16.0, 26.7)
         - 0.065 * g(lam, 501.1, 20.4, 26.2))
    y = 0.821 * g(lam, 568.8, 46.9, 40.5) + 0.286 * g(lam, 530.9, 16.3, 31.1)
    z = 1.217 * g(lam, 437.0, 11.8, 36.0) + 0.681 * g(lam, 459.0, 26.0, 13.8)
    return x, y, z


RGB_FROM_XYZ = np.array([[3.2406, -1.5372, -0.4986],
                         [-0.9689, 1.8758, 0.0415],
                         [0.0557, -0.2040, 1.0570]])


def xy_of(XYZ):
    s = XYZ.sum()
    return XYZ[0] / s, XYZ[1] / s


def xyz_lines(lines):
    wl = np.array([l[0] for l in lines], dtype=float)
    w = np.array([l[1] for l in lines], dtype=float)
    x, y, z = cmf(wl)
    return np.array([(w * x).sum(), (w * y).sum(), (w * z).sum()])


def rgb_y1(XYZ):
    return RGB_FROM_XYZ @ (XYZ / XYZ[1])


def fmt(v):
    return "(" + ", ".join(f"{float(x):.4g}" for x in v) + ")"


def dominant_wavelength(x, y, wx=1.0 / 3.0, wy=1.0 / 3.0):
    lam = np.arange(360.0, 831.0, 1.0)
    xx, yy, zz = cmf(lam)
    s = xx + yy + zz
    lx, ly = xx / s, yy / s
    vx, vy = lx - wx, ly - wy
    px, py = x - wx, y - wy
    nv = np.hypot(vx, vy) + 1e-15
    np_ = np.hypot(px, py) + 1e-15
    cosang = (vx * px + vy * py) / (nv * np_)
    return float(lam[np.argmax(cosang)])


# Ne I の可視線 26 本 (λ [nm], A [1/s], E_k [eV], J_k, 下準位)
NE = [
    (585.25, 6.150e7, 18.966, 0.0, "1s2"),
    (588.19, 1.150e7, 18.726, 1.0, "1s5"),
    (594.48, 1.130e7, 18.704, 2.0, "1s5"),
    (597.55, 3.510e6, 18.693, 1.0, "1s5"),
    (603.00, 5.610e6, 18.726, 1.0, "1s3"),
    (607.43, 6.030e7, 18.711, 0.0, "1s3"),
    (609.62, 1.810e7, 18.704, 2.0, "1s3"),
    (612.85, 6.700e5, 18.693, 1.0, "1s3"),
    (614.31, 2.820e7, 18.637, 2.0, "1s5"),
    (616.36, 1.460e7, 18.726, 1.0, "1s4"),
    (621.73, 6.370e6, 18.613, 1.0, "1s5"),
    (626.65, 2.490e7, 18.693, 1.0, "1s4"),
    (630.48, 4.160e6, 18.637, 2.0, "1s3"),
    (633.44, 1.610e7, 18.576, 2.0, "1s5"),
    (638.30, 3.210e7, 18.613, 1.0, "1s3"),
    (640.22, 5.149e7, 18.555, 3.0, "1s5"),
    (650.65, 3.000e7, 18.576, 2.0, "1s3"),
    (653.29, 1.080e7, 18.613, 1.0, "1s4"),
    (659.90, 2.320e7, 18.726, 1.0, "1s2"),
    (667.83, 2.330e7, 18.704, 2.0, "1s2"),
    (671.70, 2.170e7, 18.693, 1.0, "1s2"),
    (692.95, 1.740e7, 18.637, 2.0, "1s2"),
    (703.24, 2.660e7, 18.382, 1.0, "1s5"),
    (717.39, 2.870e6, 18.576, 2.0, "1s2"),
    (724.52, 1.010e7, 18.382, 1.0, "1s3"),
    (743.89, 2.470e6, 18.382, 1.0, "1s4"),
]
KT = 0.2
N_LOWER = {"1s5": 1.0, "1s3": 0.6, "1s4": 0.35, "1s2": 0.15}

wl = np.array([r[0] for r in NE])
A = np.array([r[1] for r in NE])
Ek = np.array([r[2] for r in NE])
Jk = np.array([r[3] for r in NE])
lo = [r[4] for r in NE]
w0 = (2.0 * Jk + 1.0) * A * np.exp(-Ek / KT) / wl
wmax = w0.max()

# ---------------- 1. 光学的に薄いネオンの色 ----------------
X0 = xyz_lines(list(zip(wl, w0)))
x0, y0 = xy_of(X0)
dw0 = dominant_wavelength(x0, y0)
rgb0 = rgb_y1(X0)
print("### 1. 光学的に薄いネオン (26 線、kT_exc = 0.2 eV)")
print()
print("| 線数 | x | y | 主波長 [nm] | 線形 RGB (Y=1) |")
print("|---|---|---|---|---|")
print(f"| {len(NE)} | {x0:.4f} | {y0:.4f} | {dw0:.0f} | {fmt(rgb0)} |")
print()
print("26 線の抜粋でも 05 の 187 線と同じ橙赤 (主波長 {:.0f} nm)。".format(dw0))
assert 0.62 < x0 < 0.72 and 0.28 < y0 < 0.36, "橙赤の範囲"
assert 585 < dw0 < 620, "主波長は 585-620 nm"

# ---------------- 2. 自己吸収 (下準位の密度差) ----------------
print()
print("### 2. 自己吸収: τ_i = κ n_l w_i / w_max、I_i = I0_i (1 - e^-τ)/τ")
print()
print("| κ | x | y | 主波長 [nm] | RGB (Y=1) | 640.2 (1s5) | 614.3 (1s5) | 585.2 (1s2) |")
print("|---|---|---|---|---|---|---|---|")
rows2 = []
idx = {r[0]: i for i, r in enumerate(NE)}
for kap in (0.0, 0.5, 1.0, 2.0, 4.0):
    tau = kap * np.array([N_LOWER[l] for l in lo]) * w0 / wmax
    with np.errstate(invalid="ignore", divide="ignore"):
        att = np.where(tau > 1e-9, (1.0 - np.exp(-tau)) / tau, 1.0)
    w = w0 * att
    X = xyz_lines(list(zip(wl, w)))
    x, y = xy_of(X)
    dw = dominant_wavelength(x, y)
    rgb = rgb_y1(X)
    rel = w / w0
    # 相対強度 (κ なしを 1 とする)
    rows2.append((kap, x, y, dw, rel[idx[640.22]], rel[idx[614.31]], rel[idx[585.25]]))
    print(f"| {kap:.1f} | {x:.4f} | {y:.4f} | {dw:.0f} | {fmt(rgb)} | "
          f"{rel[idx[640.22]]:.3f} | {rel[idx[614.31]]:.3f} | {rel[idx[585.25]]:.3f} |")
print()
print("κ を 0 → 4 に上げると、1s5 終端の重みの大きい線 (640.2, 614.3 nm) は {:.2f}, {:.2f} 倍に"
      .format(rows2[-1][4], rows2[-1][5]))
print("抑えられ、1s2 終端の 585.2 nm (重みが小さく τ が小さい) は {:.2f} 倍で残る。".format(rows2[-1][6]))
print("色度は ({:.4f}, {:.4f}) → ({:.4f}, {:.4f})。".format(
    rows2[0][1], rows2[0][2], rows2[-1][1], rows2[-1][2]))
print("主波長は {:.0f} → {:.0f} nm で、橙赤のまま (線の相対強度が変わっても色は大きくは動かない)。".format(
    rows2[0][3], rows2[-1][3]))
assert rows2[-1][4] < 0.35, "κ=4 で 640.2 nm は 0.35 倍以下"
assert rows2[-1][5] < 0.7, "κ=4 で 614.3 nm は 0.7 倍以下"
assert rows2[-1][6] > rows2[-1][4], "1s2 終端 (585.2) は 1s5 終端 (640.2) より残る"
assert 0.60 < rows2[-1][1] < 0.72 and 0.28 < rows2[-1][2] < 0.37, "自己吸収後も橙赤"
assert np.hypot(rows2[-1][1] - rows2[0][1], rows2[-1][2] - rows2[0][2]) > 0.005, "色度は動く"

# ---------------- 3. 直管と L 字管の照度分布 ----------------
R_T = 0.0075
L_T = 5000.0
H_T = 2.0
LEN = 0.8
COEF = np.pi * L_T * R_T / 2.0
A_T = 2.0 * R_T * LEN
PHI_T = np.pi * A_T * L_T


def seg_E(px, py, p0, p1, n=4001):
    t = np.linspace(0.0, 1.0, n)
    xs = p0[0] + (p1[0] - p0[0]) * t
    ys = p0[1] + (p1[1] - p0[1]) * t
    r2 = (px - xs) ** 2 + (py - ys) ** 2 + H_T**2
    return COEF * np.trapezoid(H_T / r2**1.5, t) * np.hypot(p1[0] - p0[0], p1[1] - p0[1])


def E_straight(px, py):
    return seg_E(px, py, (-LEN / 2, 0.0), (LEN / 2, 0.0))


def E_ell(px, py):
    return seg_E(px, py, (0.0, 0.0), (LEN / 2, 0.0)) + seg_E(px, py, (0.0, 0.0), (0.0, LEN / 2))


# 無限長の式との整合 (04 の E = π L R / d)
E_inf = np.pi * L_T * R_T / H_T
E_long = seg_E(0.0, 0.0, (-50.0, 0.0), (50.0, 0.0), n=200001)
print()
print("### 3. 同じ全光束 (Φ = {:.1f} lm) の直管と L 字管 (h = 2 m)".format(PHI_T))
print()
print("無限長の式 E = π L R / h = {:.1f} lx。長さ 100 m の数値積分 = {:.1f} lx (相対差 {:.1e})。".format(
    E_inf, E_long, abs(E_long - E_inf) / E_inf))
print()
print("| 床の点 (x, y) [m] | 直管 [lx] | L 字管 [lx] | 差 (L/直) |")
print("|---|---|---|---|")
pts = [(0.0, 0.0), (0.2, 0.0), (0.4, 0.0), (0.2, 0.2), (0.4, 0.4), (0.0, 0.4), (-0.2, 0.0), (0.0, -0.2)]
rows3 = []
for px, py in pts:
    es = E_straight(px, py)
    el = E_ell(px, py)
    rows3.append((px, py, es, el))
    print(f"| ({px:.1f}, {py:.1f}) | {es:.1f} | {el:.1f} | {el / es:.3f} |")
print()
gx = np.linspace(-0.6, 0.6, 25)
gy = np.linspace(-0.6, 0.6, 25)
ES = np.array([[E_straight(x, y) for x in gx] for y in gy])
EL = np.array([[E_ell(x, y) for x in gx] for y in gy])
print("床の 1.2 m 四方 (25×25 点): 直管 平均 {:.1f} lx (最大 {:.1f}、最小 {:.1f})、".format(
    ES.mean(), ES.max(), ES.min()))
print("L 字管 平均 {:.1f} lx (最大 {:.1f}、最小 {:.1f})。".format(EL.mean(), EL.max(), EL.min()))
relmax2 = np.max(np.abs(EL / ES - 1.0))
print("全光束は同じでも、直管は真下 (0, 0) が明るく端 (-0.2, 0) で落ちる。L 字管は角 (0, 0) の")
print("真下が同じ明るさで、両腕の間 (0.2, 0.2) は直管の {:.0f}%、対角 (0.4, 0.4) は直管の {:.0f}%、".format(
    rows3[3][3] / rows3[3][2] * 100, rows3[4][3] / rows3[4][2] * 100))
print("端 (-0.2, 0) は {:.1f}%。1.2 m 四方での最大の相対差は {:.1f}%。".format(
    rows3[6][3] / rows3[6][2] * 100, relmax2 * 100))
print("h = 2 m に対して管 0.8 m が小さいので差は ±5% 程度。床に近づけると差は大きくなる:")
H_T = 0.5
ES5 = np.array([[E_straight(x, y) for x in gx] for y in gy])
EL5 = np.array([[E_ell(x, y) for x in gx] for y in gy])
H_T = 2.0
print("h = 0.5 m では最大の相対差 {:.0f}% (直管の方が真下で強い)。".format(
    np.max(np.abs(EL5 / ES5 - 1.0)) * 100))
print("同じ全光束でも、形 (配光) で床面の照度分布は変わる。")
assert abs(E_long - E_inf) / E_inf < 0.02, "長さ 100 m で無限長の式に一致"
assert abs(PHI_T - np.pi * A_T * L_T) < 1e-9, "全光束は同じ"
assert abs(rows3[0][2] - rows3[0][3]) / rows3[0][2] < 0.02, "角の真下 (0,0) は直管と L 字管でほぼ同じ"
assert relmax2 > 0.03, "h=2 m でも形で分布は数 % 変わる"
assert np.max(np.abs(EL5 / ES5 - 1.0)) > 0.2, "h=0.5 m では形の差が 20% 以上"
assert abs(ES.min() - EL.min()) / ES.min() > 0.05, "端の照度は形で変わる"

print()
print("assert: すべて通過")
