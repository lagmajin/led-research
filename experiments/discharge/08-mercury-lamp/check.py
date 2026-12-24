# ============================================================
# 08-mercury-lamp: 高圧水銀ランプ (放電の輝線 + 蛍光体)
#
#   問い 1: 高圧水銀ランプの可視輝線 (404.7, 435.8, 546.1, 578.0 nm) の相対エネルギーから
#           色度はいくらか。透明 (石英のみ) と蛍光体入りで色はどう変わるか
#   問い 2: 蛍光体 (YVO4:Eu、赤 619 nm 付近の広帯域) が紫外 (313.2, 365.0 nm) を可視に
#           変換する割合を変えると、色温度はどう動くか。実ランプの 3900-5900 K に入るか
#   問い 3: 404.7 nm (紫) の自己吸収 (高圧で相対的に弱まる) は色度をどれだけ変えるか
#   問い 4: 水銀の蒸気圧 (Antoine) から、点灯直後に必要な温度と圧力はいくらか。
#           冷えた水銀がほとんど蒸気にならないこと (立ち上がり 約 4 分) を確かめる
#
#   前提:
#   - 等色関数は Wyman, Sloan, Shirley (2013) の解析近似、360-830 nm 1 nm 格子。
#     輝線は波長でのデルタ関数として等色関数の値を直接重みに掛ける (1 nm の線幅なし)。
#   - 相対分光エネルギー (400 W ランプ、404.7 nm = 1.00) は JOSA 56, 1693 (1966) Table I:
#     313.2: 0.12, 365.0: 2.24, 404.7: 1.00, 435.8: 1.23, 546.1: 1.70, 578.0: 1.05。
#     (578.0 は 577.0 + 579.0 の 2 線の和。外球ガラスは 300 nm 未満を切る。)
#   - 蛍光体: YVO4:Eu (赤橙、ピーク 619 nm、半値幅 ~95 nm) をガウスで表す (σ = 40 nm)。
#     高圧水銀ランプの蛍光体は 313.2 と 365.0 nm の紫外を吸収して赤に変換する (Philips
#     照明マニュアル、Sylvania 技術資料)。紫外→赤の変換率 η_uv は 0-1 で振る。
#     (量子効率 × ストークス損失 (619/365 = 1.70) から実用は 0.5 前後)
#   - 実ランプ: 水銀灯 25-58 lm/W、CRI 15 (透明) / 50 (蛍光体)、色温度 3900-5900 K、
#     点灯から 80% まで約 4 分 (FHWA Module 2、LBNL、Silicon Chip)。
#   - 水銀の蒸気圧: Antoine 式 log10(P/bar) = 4.857 - 3007 / (T - 10) [K] (NIST、
#     400-630 K で有効)。630 K (沸点 357 °C) で 1.01 bar。300 K など範囲外は外挿。
#     高圧水銀ランプの動作圧力は 2-15 気圧 (1 atm = 1.013 bar)。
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


LAM = np.arange(360.0, 831.0, 1.0)
RGB_FROM_XYZ = np.array([[3.2406, -1.5372, -0.4986],
                         [-0.9689, 1.8758, 0.0415],
                         [0.0557, -0.2040, 1.0570]])


def xy_of(XYZ):
    s = XYZ.sum()
    return XYZ[0] / s, XYZ[1] / s


def cct_mccamy(x, y):
    n = (x - 0.3320) / (y - 0.1858)
    return -437.0 * n**3 + 3601.0 * n**2 - 6861.0 * n + 5514.31


def xyz_lines(lines):
    wl = np.array([l[0] for l in lines], dtype=float)
    w = np.array([l[1] for l in lines], dtype=float)
    x, y, z = cmf(wl)
    return np.array([(w * x).sum(), (w * y).sum(), (w * z).sum()])


def xyz_band(lam0, sigma, weight):
    spd = np.exp(-0.5 * ((LAM - lam0) / sigma) ** 2)
    spd = spd / np.trapezoid(spd, LAM) * weight
    x, y, z = cmf(LAM)
    return np.array([np.trapezoid(spd * x, LAM),
                     np.trapezoid(spd * y, LAM),
                     np.trapezoid(spd * z, LAM)])


def fmt(v):
    return "(" + ", ".join(f"{float(x):.4g}" for x in v) + ")"


# JOSA 56, 1693 Table I (400 W ランプ、404.7 nm = 1.00)
UV = [(313.2, 0.12), (365.0, 2.24)]
VIS = [(404.7, 1.00), (435.8, 1.23), (546.1, 1.70), (578.0, 1.05)]
E_UV = sum(w for _, w in UV)
E_VIS = sum(w for _, w in VIS)
RED_LAM, RED_SIGMA = 619.0, 40.0


def coated_xyz(eta_uv):
    return xyz_lines(VIS) + xyz_band(RED_LAM, RED_SIGMA, eta_uv * E_UV)


# ---------------- 1. 透明 (石英のみ) と蛍光体入り ----------------
print("### 1. 高圧水銀ランプの輝線モデル (JOSA 56, 1693 Table I、400 W ランプ)")
print()
print(f"紫外: {UV} (合計 {E_UV:.2f})、可視: {VIS} (合計 {E_VIS:.2f})。")
print()
Xc = xyz_lines(VIS)
xc, yc = xy_of(Xc)
print("| ランプ | 条件 | x | y | 参考: McCamy 色温度 [K] | 線形 RGB (Y = 1) |")
print("|---|---|---|---|---|---|")
rgb_c = RGB_FROM_XYZ @ (Xc / Xc[1])
print(f"| 透明 (石英) | 可視 4 線のみ | {xc:.4f} | {yc:.4f} | {cct_mccamy(xc, yc):.0f} | {fmt(rgb_c)} |")
for eta in (0.3, 0.5, 0.6, 0.8):
    X = coated_xyz(eta)
    x, y = xy_of(X)
    rgb = RGB_FROM_XYZ @ (X / X[1])
    print(f"| 蛍光体入り | η_uv = {eta:.1f} | {x:.4f} | {y:.4f} | {cct_mccamy(x, y):.0f} | {fmt(rgb)} |")
print()
print("透明は青緑白 (x ≈ 0.295, y ≈ 0.386、参考 6900 K)。可視の 4 線に赤がない。")
print("蛍光体の赤を足すと白 (McCamy 5000 K 前後) へ寄る。")
print()
# 透明は軌跡から遠いので McCamy は参考値。蛍光体入りは軌跡の近く (色温度が意味を持つ)。
assert 0.27 < xc < 0.32 and 0.36 < yc < 0.41
assert xc < 0.34

# ---------------- 2. 蛍光体の変換率 η_uv と色温度 ----------------
print("### 2. 蛍光体 (YVO4:Eu、619 nm、σ = 40 nm) の変換率 η_uv を振る")
print()
print("| η_uv | 赤の割合 (赤 / 全可視) | x | y | 色温度 (McCamy) [K] |")
print("|---|---|---|---|---|")
xs, ys, cs = [], [], []
etas = np.round(np.arange(0.0, 1.21, 0.1), 2)
for eta in etas:
    X = coated_xyz(eta)
    red = xyz_band(RED_LAM, RED_SIGMA, eta * E_UV)[1]
    share = red / X[1]
    x, y = xy_of(X)
    xs.append(x); ys.append(y); cs.append(cct_mccamy(x, y))
    print(f"| {eta:.1f} | {share:.3f} | {x:.4f} | {y:.4f} | {cct_mccamy(x, y):.0f} |")
xs = np.array(xs); ys = np.array(ys); cs = np.array(cs)
print()
target = 4500.0
k = int(np.argmin(np.abs(cs - target)))
print(f"η_uv = {etas[k]:.1f} で色温度 {cs[k]:.0f} K (目標 {target:.0f} K に最も近い)。"
      f" η_uv = 0.5 で {cs[np.where(etas == 0.5)[0][0]]:.0f} K。")
print(f"色温度は η_uv とともに単調に下がる ({cs[0]:.0f} → {cs[-1]:.0f} K)。"
      f" 実ランプの蛍光体入り 3900-5900 K は η_uv ≈ 0.3-0.6 に対応する。")
print()
assert np.all(np.diff(cs) < 0)
assert abs(cs[np.where(etas == 0.5)[0][0]] - target) < 900.0
assert 0.25 < etas[k] < 1.05

# ---------------- 3. 404.7 nm の自己吸収 ----------------
print("### 3. 404.7 nm (紫) の自己吸収 (相対重み 1.00 → 0.20) — 透明ランプ")
print()
print("| 404.7 nm の重み | x | y | 参考: McCamy [K] | 線形 RGB (Y = 1) |")
print("|---|---|---|---|---|")
x0_abs, y0_abs = None, None
for w404 in (1.00, 0.75, 0.50, 0.30, 0.20):
    lines = [(404.7, w404)] + VIS[1:]
    X = xyz_lines(lines)
    x, y = xy_of(X)
    if x0_abs is None:
        x0_abs, y0_abs = x, y
    rgb = RGB_FROM_XYZ @ (X / X[1])
    print(f"| {w404:.2f} | {x:.4f} | {y:.4f} | {cct_mccamy(x, y):.0f} | {fmt(rgb)} |")
X_low = xyz_lines([(404.7, 0.20)] + VIS[1:])
x1, y1 = xy_of(X_low)
print()
print(f"404.7 を 1.00 → 0.20 にすると (x, y) は ({x0_abs:.4f}, {y0_abs:.4f}) → ({x1:.4f}, {y1:.4f})、"
      f"|dx|+|dy| = {abs(x1 - x0_abs) + abs(y1 - y0_abs):.4f}。紫が減り、緑側 (y 上) へ動く。")
print()
assert x1 > x0_abs and y1 > y0_abs

# ---------------- 4. 水銀の蒸気圧と立ち上がり ----------------
def p_sat_hg(T):
    """Antoine (bar): log10(P/bar) = 4.857 - 3007 / (T - 10)。"""
    return 10.0 ** (4.857 - 3007.0 / (T - 10.0))


def T_of_p(p_bar):
    return 3007.0 / (4.857 - np.log10(p_bar)) + 10.0


print("### 4. 水銀の蒸気圧 (Antoine) と動作圧力")
print()
print("| T [K] | T [°C] | 蒸気圧 [Pa] | 蒸気圧 [bar] | 備考 |")
print("|---|---|---|---|---|")
notes = {300.0: "常温 (外挿)", 400.0: "", 500.0: "", 600.0: "", 630.0: "沸点 357 °C",
         700.0: "高圧放電の動作域 (外挿)"}
for T in (300.0, 400.0, 500.0, 600.0, 630.0, 700.0):
    p = p_sat_hg(T)
    print(f"| {T:.0f} | {T - 273.15:.0f} | {p * 1e5:.3g} | {p:.4g} | {notes[T]} |")
print()
T2, T15 = T_of_p(2 * 1.01325), T_of_p(15 * 1.01325)
print(f"動作圧力 2-15 気圧 (2.03-15.2 bar) に対応する水銀温度は {T2:.0f}-{T15:.0f} K"
      f" ({T2 - 273.15:.0f}-{T15 - 273.15:.0f} °C)。")
print(f"常温 300 K の蒸気圧は {p_sat_hg(300.0) * 1e5:.3g} Pa で動作圧力の"
      f" {p_sat_hg(300.0) / p_sat_hg(T2):.2e} 倍しかない。")
print("点灯直後はアルゴンの弱い放電で、水銀の蒸気圧が上がるにつれ輝線と蛍光体の光が増える。"
      " 80% まで約 4 分 (実測)。")
print()
assert 600.0 < T2 < 700.0 and 700.0 < T15 < 900.0
assert p_sat_hg(300.0) < 1e-4 and abs(p_sat_hg(630.0) - 1.0) < 0.1
print("assert: すべて通過")
