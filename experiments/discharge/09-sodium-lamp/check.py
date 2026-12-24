# ============================================================
# 09-sodium-lamp: ナトリウム灯 (低圧 SOX の単色光と高圧 HPS の自己吸収)
#
#   問い 1: 低圧 Na の D 線 (589.0 nm : 589.6 nm = 2 : 1) の色度・線形 RGB・
#           放射束あたりの視感効率 K [lm/W_rad] はいくらか。実ランプの 180 lm/W と比べる
#   問い 2: 単色光の下で物体色 (8 パッチ) はどれだけずれるか (02 のメタメリズムの極端な例)
#   問い 3: 高圧 Na (HPS) の圧力広がり (幅 σ) と自己反転 (中心のへこみ d) を入れると、
#           色度・色温度・K はどう動くか。D 線だけの広がりで HPS の色 (公表 1900-2100 K)
#           を説明できるか
#
#   前提:
#   - 等色関数は Wyman, Sloan, Shirley (2013) の解析近似。
#   - 低圧 Na (SOX): 589.0 nm (D2) と 589.6 nm (D1) の 2 線だけ。強度比は上準位の統計重み
#     (2P3/2 : 2P1/2 = 4 : 2) から 2 : 1。他の線 (Na 568.8 nm など) とネオンは無視する。
#     実ランプ: 発光効率 180 lm/W (最高 ~200)、すべての入力を D 線にしたときの限界 520 lm/W
#     (TU/e 論文、rp-photonics、SLL Lighting Handbook)。動作 Na 蒸気圧 0.5 Pa、管壁 260 °C。
#     色温度 1700-1800 K (公表値)、CRI は 0 (Ra は負になるとも)。
#   - 高圧 Na (HPS): D2/D1 の 0.6 nm の分裂は広がりに埋もれるので、589.3 nm の 1 本の帯で表す:
#       S(λ) = G(λ; 589.3, σ) [1 - d G(λ; 589.3, 0.25 σ)]
#     G はガウス (G(x; μ, s) = exp(-0.5 ((x-μ)/s)^2))。σ は圧力広がりの幅、d は冷たい
#     外層の Na による中心の自己吸収の深さ (d → 1 で中心が 0 に近づく)。d = 0 は単純な
#     幅 σ の帯。実ランプ: 色温度 1900-2100 K、CRI 22-25、発光効率 100-140 lm/W
#     (FHWA Module 2、LBNL)。
#   - 物体色: 02 と同じく 8 つのガウス型反射率 (中心 450-625 nm、σ = 25 nm、
#     ρ = 0.05 + 0.8 g)。CIELAB の白は各照明の XYZ (完全拡散反射面)。
#     基準照明は 4000 K 黒体。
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


LAM = np.arange(360.0, 831.0, 0.5)
RGB_FROM_XYZ = np.array([[3.2406, -1.5372, -0.4986],
                         [-0.9689, 1.8758, 0.0415],
                         [0.0557, -0.2040, 1.0570]])


def xy_of(XYZ):
    s = XYZ.sum()
    return XYZ[0] / s, XYZ[1] / s


def cct_mccamy(x, y):
    n = (x - 0.3320) / (y - 0.1858)
    return -437.0 * n**3 + 3601.0 * n**2 - 6861.0 * n + 5514.31


def K_rad_lines(lines):
    """デルタ輝線の放射束あたりの視感効率 [lm/W_rad] = 683 * Σ w ȳ / Σ w。"""
    wl = np.array([l[0] for l in lines], dtype=float)
    w = np.array([l[1] for l in lines], dtype=float)
    _, y, _ = cmf(wl)
    return 683.0 * float((w * y).sum() / w.sum())


def K_rad_spd(spd, lam):
    """連続スペクトルの K [lm/W_rad] = 683 * ∫ S ȳ dλ / ∫ S dλ。"""
    _, y, _ = cmf(lam)
    return 683.0 * float(np.trapezoid(spd * y, lam) / np.trapezoid(spd, lam))


def xyz_lines(lines):
    wl = np.array([l[0] for l in lines], dtype=float)
    w = np.array([l[1] for l in lines], dtype=float)
    x, y, z = cmf(wl)
    return np.array([(w * x).sum(), (w * y).sum(), (w * z).sum()])


def xyz_grid(spd):
    x, y, z = cmf(LAM)
    return np.array([np.trapezoid(spd * x, LAM),
                     np.trapezoid(spd * y, LAM),
                     np.trapezoid(spd * z, LAM)])


def lab(XYZ, white):
    def f(t):
        e = (6.0 / 29.0) ** 3
        t = np.asarray(t, dtype=float)
        return np.where(t > e, np.cbrt(t), t / (3 * (6.0 / 29.0) ** 2) + 4.0 / 29.0)
    fx, fy, fz = f(XYZ[0] / white[0]), f(XYZ[1] / white[1]), f(XYZ[2] / white[2])
    return np.array([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)])


def fmt(v):
    return "(" + ", ".join(f"{float(x):.4g}" for x in v) + ")"


D_LINES = [(589.0, 2.0), (589.6, 1.0)]   # 低圧 Na: D2 : D1 = 2 : 1
SOX = xyz_lines(D_LINES)

# ---------------- 1. 低圧 Na の色と視感効率 ----------------
print("### 1. 低圧 Na (SOX) の D 線 589.0 : 589.6 = 2 : 1")
print()
x_s, y_s = xy_of(SOX)
K_s = K_rad_lines(D_LINES)
rgb_s = RGB_FROM_XYZ @ (SOX / SOX[1])
# 単色光の色度 (360-830 nm) から主波長を探す
wl_mono = np.arange(360.0, 831.0, 0.1)
xm, ym, zm = cmf(wl_mono)
sum_m = xm + ym + zm
xm, ym = xm / sum_m, ym / sum_m
dist = np.hypot(xm - x_s, ym - y_s)
dom = wl_mono[int(np.argmin(dist))]
print("| 項目 | 値 |")
print("|---|---|")
print(f"| 色度 (x, y) | ({x_s:.4f}, {y_s:.4f}) |")
print(f"| 主波長 (単色光の軌跡で最も近い波長) | {dom:.2f} nm |")
print(f"| 参考: McCamy 色温度 (軌跡の外なので目安) | {cct_mccamy(x_s, y_s):.0f} K |")
print(f"| 線形 RGB (Y = 1) | {fmt(rgb_s)} |")
print(f"| K = 683 Σ w ȳ / Σ w [lm/W_rad] | {K_s:.1f} |")
print(f"| 実ランプ 180 lm/W / K | {180.0 / K_s:.3f} |")
print()
print(f"単色 589 nm 付近の K は {K_s:.1f} lm/W_rad で、文献の限界 520 lm/W とほぼ同じ"
      f" (+{K_s / 520.0 - 1:.1%})。実ランプ 180 lm/W は K の {180.0 / K_s:.1%}。")
print("残りは電極・熱損失・赤外 (Na の他の線と管の放射) などで、単色性の代償ではない。")
print()
assert abs(K_s - 520.0) < 12.0
assert 0.55 < x_s < 0.60 and 0.40 < y_s < 0.45
assert rgb_s[2] < 0.0 and rgb_s[0] > 1.5 and rgb_s[1] < 0.8

# ---------------- 2. 単色光の下の物体色 ----------------
centers = np.array([450.0, 475.0, 500.0, 525.0, 550.0, 575.0, 600.0, 625.0])
rho = np.array([0.05 + 0.8 * g(LAM, c0, 25.0) for c0 in centers])  # (8, N)


def xyz_sox_line(rho_k, lam0):
    """単色線 lam0 に対するパッチの XYZ (デルタ線の重み 2 または 1)。"""
    w = 2.0 if lam0 < 589.3 else 1.0
    x, y, z = [float(v[0]) for v in cmf(np.array([lam0]))]
    r = float(np.interp(lam0, LAM, rho_k))
    return w * r * np.array([x, y, z])


BB4000 = xyz_grid(planck_nm(LAM, 4000.0))
x4, y4 = xy_of(BB4000)
print("### 2. 単色光 (SOX) と 4000 K 黒体の下での 8 パッチの物体色 (CIELAB)")
print()
print("| パッチ中心 [nm] | ρ(589 nm) | 4000 K: (x, y) | SOX: (x, y) | 4000 K: (L*, a*, b*) | SOX: (L*, a*, b*) | ΔE*ab |")
print("|---|---|---|---|---|---|---|")
xs_p, ys_p, dE = [], [], []
white_sox = SOX
for k, c0 in enumerate(centers):
    X_bb = xyz_grid(planck_nm(LAM, 4000.0) * rho[k])
    X_sx = xyz_sox_line(rho[k], 589.0) + xyz_sox_line(rho[k], 589.6)
    xb, yb = xy_of(X_bb)
    xsx, ysx = xy_of(X_sx)
    xs_p.append(xsx); ys_p.append(ysx)
    lab_b = lab(X_bb, BB4000)
    lab_s = lab(X_sx, white_sox)
    de = float(np.linalg.norm(lab_b - lab_s))
    dE.append(de)
    print(f"| {c0:.0f} | {rho[k][np.searchsorted(LAM, 589.3)]:.3f} | ({xb:.4f}, {yb:.4f}) | "
          f"({xsx:.4f}, {ysx:.4f}) | ({lab_b[0]:.1f}, {lab_b[1]:.1f}, {lab_b[2]:.1f}) | "
          f"({lab_s[0]:.1f}, {lab_s[1]:.1f}, {lab_s[2]:.1f}) | {de:.1f} |")
dE = np.array(dE)
xs_p = np.array(xs_p); ys_p = np.array(ys_p)
print()
print(f"SOX の下では 8 パッチの色度が (x, y) = ({xs_p.min():.4f}-{xs_p.max():.4f}, "
      f"{ys_p.min():.4f}-{ys_p.max():.4f}) にほぼ重なる (色相が消え、明るさ L* だけが残る)。")
print(f"4000 K 黒体との ΔE*ab は平均 {dE.mean():.1f}、最大 {dE.max():.1f} (パッチ {centers[int(np.argmax(dE))]:.0f} nm)。")
print()
assert (xs_p.max() - xs_p.min()) < 0.01 and (ys_p.max() - ys_p.min()) < 0.01
assert dE.mean() > 25.0

# ---------------- 3. 高圧 Na (HPS) の圧力広がりと自己反転 ----------------
LAM_F = np.arange(540.0, 660.0, 0.02)
xf, yf, zf = cmf(LAM_F)


def hps_spd(sigma, depth):
    """589.3 nm のガウス帯 (幅 σ) に、中心の自己吸収 (深さ depth) を掛けた形。"""
    x0 = LAM_F - 589.3
    S = np.exp(-0.5 * (x0 / sigma) ** 2) * (1.0 - depth * np.exp(-0.5 * (x0 / (0.25 * sigma)) ** 2))
    return np.clip(S, 0.0, None)


def hps_xyz(S):
    return np.array([np.trapezoid(S * xf, LAM_F),
                     np.trapezoid(S * yf, LAM_F),
                     np.trapezoid(S * zf, LAM_F)])


def hps_row(sigma, depth):
    S = hps_spd(sigma, depth)
    X = hps_xyz(S)
    x, y = xy_of(X)
    dip = float(np.interp(589.3, LAM_F, S) / S.max())
    return x, y, cct_mccamy(x, y), K_rad_spd(S, LAM_F), dip


print("### 3. 高圧 Na (HPS): 589.3 nm の帯、幅 σ と自己吸収の深さ d")
print()
print("表 3a: d = 0.5 に固定して幅 σ を振る")
print()
print("| σ [nm] | x | y | 色温度 (McCamy) [K] | K [lm/W_rad] | 中心 (589.3 nm) / 山 |")
print("|---|---|---|---|---|---|")
rows_a = {}
for sig in (0.5, 1.0, 2.0, 4.0, 6.0, 8.0):
    rows_a[sig] = hps_row(sig, 0.5)
    x, y, T, K, dip = rows_a[sig]
    print(f"| {sig:g} | {x:.4f} | {y:.4f} | {T:.0f} | {K:.1f} | {dip:.3f} |")
print()
print("表 3b: σ = 4 nm に固定して自己吸収の深さ d を振る")
print()
print("| d | x | y | 色温度 (McCamy) [K] | K [lm/W_rad] | 中心 (589.3 nm) / 山 |")
print("|---|---|---|---|---|---|")
rows_b = {}
for dep in (0.0, 0.25, 0.5, 0.75, 0.9):
    rows_b[dep] = hps_row(4.0, dep)
    x, y, T, K, dip = rows_b[dep]
    print(f"| {dep:.2f} | {x:.4f} | {y:.4f} | {T:.0f} | {K:.1f} | {dip:.3f} |")
print()
all_rows = list(rows_a.values()) + list(rows_b.values())
xs_all = np.array([r[0] for r in all_rows]); ys_all = np.array([r[1] for r in all_rows])
cs_all = np.array([r[2] for r in all_rows]); ks_all = np.array([r[3] for r in all_rows])
shift = (xs_all.max() - xs_all.min()) + (ys_all.max() - ys_all.min())
print(f"σ 0.5-8 nm・d 0-0.9 の全範囲で (x, y) の変化は {shift:.4f}、色温度は "
      f"{cs_all.min():.0f}-{cs_all.max():.0f} K (公表の HPS 1900-2100 K のすぐ下)。")
print(f"K は σ と d とともに下がる (最大 {ks_all.max():.1f} → 最小 {ks_all.min():.1f} lm/W_rad、"
      f" {ks_all.min() / ks_all.max() - 1:+.1%})。")
print(f"自己反転 (d) を入れても中心の深さは {rows_b[0.9][4]:.2f} 倍で、色度への寄与は"
      f" 幅 σ より小さい。HPS の色は Na の D 帯そのもの (橙黄) で、"
      f"自己吸収で大きくは変わらない。")
print()
assert shift < 0.01
assert 1800.0 < cs_all.min() and cs_all.max() < 1950.0
assert rows_a[0.5][3] > rows_a[8.0][3] and rows_b[0.0][3] > rows_b[0.9][3]
dips_b = [rows_b[dep][4] for dep in sorted(rows_b)]
assert all(dips_b[i] > dips_b[i + 1] for i in range(len(dips_b) - 1))
assert abs(rows_b[0.0][4] - 1.0) < 1e-9 and rows_b[0.9][4] < 0.2
print("assert: すべて通過")
