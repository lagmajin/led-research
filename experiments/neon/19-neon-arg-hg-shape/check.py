# ============================================================
# 19-neon-arg-hg-shape: 他ガス (Ar-Hg 混合放電) の色と文字形状 (Z 字) の配光
#
#   問い 1: 蛍光体なしの低圧 Hg 放電 (Ar バッファ) の可視線は、青白い色 (公表の
#           色温度 6000 K) になるか。黄色二重線の重みはいくらになるか
#   問い 2: Ar を混ぜると色はどう動くか。Ar だけの可視放電の色は何か
#   問い 3: 文字形状 (Z 字) のネオン管の水平面配光は、同じ管長の直管とどう違うか
#
#   前提:
#   - 等色関数は Wyman, Sloan, Shirley (2013) の解析近似 (360-830 nm)。
#   - 低圧 Hg 放電 (Ar バッファ、蛍光体なし) の可視線は 404.66, 435.83, 546.07,
#     577.0/579.07 nm。見た目は青白 (clear glass で CCT ~6000 K、Ra ~15)。
#     出典: Lighting design and engineering centre の資料、lamptech.co.uk、
#     Jüstel 講義 (Low Pressure Discharge Lamps)。Ar-Hg 管の Hg が主役で Ar の
#     放射は小さい (Don Klipstein)。
#   - 404.66, 435.83, 546.07 nm は同じ上準位 7³S₁ から 6³P₀, 6³P₁, 6³P₂ への遷移なので、
#     光子の割合は NIST の A_ki (2.07e7, 5.60e7, 4.90e7 s⁻¹) の比
#     0.42 : 1.14 : 1.00。577/579 nm (6¹D₂ → 6¹P₁) の重み w_y は A 比から出せないので、
#     実測の色温度 6000 K に合わせて 0.05-2.5 の格子で探す。
#   - Ar の可視線: 5p→4s の青紫 (415.86, 420.07 nm) は赤 (696.54, 706.72, 738.40,
#     750.39, 763.51 nm) より 10-30 倍弱く、赤が Ar の可視の主成分。811.53 nm は
#     近赤外 (等色関数がほぼ 0)。青紫は赤の 1/20 と仮定 (Antwerp のモデル研究の
#     「10-30 倍弱い」の中央値)。Ar の混合比 a = Ar の赤の合計 / Hg 546.1 nm の重み。
#   - 文字形状: Z 字を垂直な看板面内の直線 5 本で表す。縦 2 本 (各 0.4 m)、横 2 本
#     (各 0.4 m)、斜め 1 本 (0.4√2 = 0.5657 m)。全管長 L_tot = 2.1657 m。
#     水平面 (看板に垂直な面内) の遠方配光: 各セグメントの寄与は
#     L D l × sin(軸と視方向の角)。縦の管は sin = 1 (一定)、横の管は |cos θ|、
#     斜めの管は sqrt(1 - 0.5 sin²θ)。θ は看板の法線からの水平角。
#     管の直径 D = 15 mm、輝度 L = 5000 cd/m²。全光束 Φ = π L D L_tot。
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


def xyz_lines(lines):
    wl = np.array([l[0] for l in lines], dtype=float)
    w = np.array([l[1] for l in lines], dtype=float)
    x, y, z = cmf(wl)
    return np.array([(w * x).sum(), (w * y).sum(), (w * z).sum()])


def xy_of(XYZ):
    s = XYZ.sum()
    return XYZ[0] / s, XYZ[1] / s


def cct_mccamy(x, y):
    n = (x - 0.3320) / (y - 0.1858)
    return -437.0 * n**3 + 3601.0 * n**2 - 6861.0 * n + 5514.31


def K_rad_lines(lines):
    wl = np.array([l[0] for l in lines], dtype=float)
    w = np.array([l[1] for l in lines], dtype=float)
    return 683.0 * (w * cmf(wl)[1]).sum() / w.sum()


def rgb_y1(XYZ):
    return RGB_FROM_XYZ @ (XYZ / XYZ[1])


def fmt(v):
    return "(" + ", ".join(f"{float(x):.4g}" for x in v) + ")"


# ---------------- 1. 低圧 Hg 放電 (蛍光体なし) ----------------
W404, W436, W546 = 0.42, 1.14, 1.00  # 7³S₁ → 6³P₀, 6³P₁, 6³P₂ (NIST A_ki の比)


def hg_lines(wy):
    return [(404.66, W404), (407.78, 0.01), (435.83, W436), (546.07, W546),
            (577.0, wy / 2.0), (579.07, wy / 2.0)]


print("### 1. 低圧 Hg 放電 (蛍光体なし) の可視線と、黄色二重線の重み w_y")
print()
print("A_ki の比: 404.66 : 435.83 : 546.07 = 0.42 : 1.14 : 1.00 (同じ上準位 7³S₁ から)")
print()
print("| w_y (577/579 の重み) | x | y | 色温度 (McCamy) [K] | 線形 RGB (Y=1) |")
print("|---|---|---|---|---|")
rows1 = []
for wy in (0.2, 0.5, 1.0, 1.33, 1.5, 2.0):
    X = xyz_lines(hg_lines(wy))
    x, y = xy_of(X)
    rows1.append((wy, x, y, cct_mccamy(x, y)))
    print(f"| {wy:.2f} | {x:.4f} | {y:.4f} | {cct_mccamy(x, y):.0f} | {fmt(rgb_y1(X))} |")
print()
# 公表の CCT 6000 K に合わせて w_y を探す
grid = np.arange(0.05, 2.5, 0.01)
best_wy, best_c, best_xy = None, None, None
for wy in grid:
    X = xyz_lines(hg_lines(wy))
    x, y = xy_of(X)
    c = cct_mccamy(x, y)
    if best_c is None or abs(c - 6000.0) < abs(best_c - 6000.0):
        best_wy, best_c, best_xy = wy, c, (x, y)
XHG = xyz_lines(hg_lines(best_wy))
xhg, yhg = best_xy
khg = K_rad_lines(hg_lines(best_wy))
print("公表の CCT 6000 K に合わせた w_y = {:.2f} (CCT {:.0f} K)、xy = ({:.4f}, {:.4f})、".format(
    best_wy, best_c, xhg, yhg))
print("K_rad = {:.0f} lm/W_rad、RGB = {}。".format(khg, fmt(rgb_y1(XHG))))
print("青 (435.8 nm) が緑 (546.1 nm) と拮抗するので青白になり、赤がないため演色性は低い")
print("(公表 Ra = 15)。")
assert abs(best_c - 6000.0) < 50.0, "w_y を振ると CCT 6000 K がある"
assert 0.30 < xhg < 0.34 and 0.34 < yhg < 0.38, "青白の色度 (x < y)"
R_, G_, B_ = rgb_y1(XHG)
assert 0.7 < B_ < 1.0 and 0.8 < R_ < 1.1 and min(R_, G_, B_) > 0.5, "青白で RGB に負がない"
assert 300 < khg < 450, "K_rad は 300-450 lm/W_rad"

# ---------------- 2. Ar の混合 ----------------
AR_BLUE = [(415.86, 0.05), (420.07, 0.05)]
AR_RED = [(696.54, 1.0), (706.72, 1.0), (738.40, 1.0), (750.39, 1.0), (763.51, 1.0), (811.53, 1.0)]
AR = AR_BLUE + AR_RED
X_AR = xyz_lines(AR_BLUE + AR_RED[:5])
xar, yar = xy_of(X_AR)
X_AR_NIR = xyz_lines([(811.53, 1.0)])
rel_nir = X_AR_NIR.sum() / X_AR.sum()
print()
print("### 2. Ar の混合 (a = Ar 赤の合計 / Hg 546.1 nm の重み)")
print()
print("Ar だけ (可視、811.5 nm を除く): xy = ({:.4f}, {:.4f})、RGB = {} (薄紫 lavender)。".format(
    xar, yar, fmt(rgb_y1(X_AR))))
print("811.53 nm (近赤外) の XYZ の大きさは Ar 可視の合計の {:.1e} 倍で、色度に効かない。".format(rel_nir))
print()
print("| a | x | y | 色温度 (McCamy) [K] | 差 |Δxy| (Hg のみから) |")
print("|---|---|---|---|---|")
rows2 = []
for a in (0.0, 0.1, 0.5, 1.0, 3.0):
    X = XHG + a * X_AR
    x, y = xy_of(X)
    dxy = np.hypot(x - xhg, y - yhg)
    rows2.append((a, x, y, cct_mccamy(x, y), dxy))
    print(f"| {a:.1f} | {x:.4f} | {y:.4f} | {cct_mccamy(x, y):.0f} | {dxy:.4f} |")
print()
print("Ar を Hg の 3 倍まで混ぜても色度の差は {:.4f} で、色はほとんど変わらない。".format(rows2[-1][4]))
print("Ar の赤 (696-764 nm) は等色関数が小さいので、Ar の放射が増えても明るさ・色への")
print("寄与は小さい (Don Klipstein: Ar の放射は無視できる)。Ar だけの放電は薄紫 (lavender)。")
assert xar < 0.30 and yar < 0.16, "Ar だけは薄紫 (y が小さい)"
assert rel_nir < 1e-2, "811.5 nm は可視の色度にほとんど効かない"
assert rows2[3][4] < 0.01, "Ar を Hg と同じ重みにしても色度差は 0.01 未満"
assert rows2[-1][4] < 0.02, "Ar 3 倍でも色度差は小さい"

# ---------------- 3. Z 字 (文字形状) の水平面配光 ----------------
D_T = 0.015
L_T = 5000.0
h = 0.4
L_SEG = [("縦", 0.4), ("縦", 0.4), ("横", 0.4), ("横", 0.4), ("斜め", h * np.sqrt(2.0))]
L_TOT = sum(l for _, l in L_SEG)
# 円柱ランバート側面の全光束 Φ=πAL、側面積 A=πDℓ → Φ=π²DℓL (04 の単位長 2π²RL、10 の Φ=πAL と同じ。旧 πDℓL は π 不足)
PHI = np.pi**2 * L_T * D_T * L_TOT


def I_Z(theta):
    v = np.deg2rad(theta)
    return (0.8 * 1.0 + 0.8 * abs(np.cos(v)) + h * np.sqrt(2.0) * np.sqrt(1.0 - 0.5 * np.sin(v) ** 2))


def I_straight_h(theta):
    return L_TOT * abs(np.cos(np.deg2rad(theta)))


def I_straight_v(theta):
    return np.full_like(np.asarray(theta, dtype=float), L_TOT)


th = np.linspace(-90.0, 90.0, 1801)
IZ = np.array([I_Z(t) for t in th])
print()
print("### 3. Z 字 (全管長 {:.2f} m、Φ = {:.1f} lm) の水平面配光 (L D = 75 cd/m)".format(L_TOT, PHI))
print()
print("| 角度 θ [度] | Z 字 | 直管 (横、同じ管長) | 直管 (縦、同じ管長) |")
print("|---|---|---|---|")
rows3 = []
for t in (0.0, 30.0, 45.0, 60.0, 90.0):
    iz = I_Z(t)
    ih = I_straight_h(t)
    iv = L_TOT
    rows3.append((t, iz, ih, iv))
    print(f"| {t:.0f} | {iz:.3f} | {ih:.3f} | {iv:.3f} |")
print()
print("Z 字: 法線方向 (0°) は {:.3f} で直管と同じ (全部の管が視線に垂直)。90° でも {:.3f} 残る.".format(
    rows3[0][1], rows3[-1][1]))
print("最大 / 最小 = {:.2f}。横の直管は 0° で {:.3f}、90° で 0 (最大 / 最小 = ∞)。".format(
    rows3[0][1] / rows3[-1][1], rows3[0][2]))
print("縦の直管は 90° まで {:.3f} で一定 (最大 / 最小 = 1)。".format(L_TOT))
print("文字の形 (縦・横・斜めの管の向き) で、同じ全光束でも水平面の配光が変わる。")
assert abs(rows3[0][1] - L_TOT) < 1e-9, "Z 字の法線方向は全管長と同じ"
assert abs(rows3[0][1] - rows3[0][2]) < 1e-9, "同方向の直管 (横) と同じ"
assert rows3[-1][1] > 1.0 and rows3[-1][2] < 1e-9, "Z 字は 90° でも光るが横の直管は 0"
assert 1.5 < rows3[0][1] / rows3[-1][1] < 2.0, "Z 字の最大 / 最小は 1.5-2"
assert abs(PHI - L_TOT * 2 * np.pi**2 * (D_T / 2) * L_T) < 1e-6, "全光束は 04 の単位長光束 2π²RL × 管長と一致"
assert 1000.0 < PHI < 2200.0, "Z 字ネオン (2.17 m, L=5000 cd/m²) の全光束は 1000-2200 lm 程度"
assert np.max(IZ) - np.min(IZ) > 0.5, "Z 字の配光は一様でない"

print()
print("assert: すべて通過")
