import numpy as np

# ============================================================
# 01-incandescent-blackbody: 白熱灯 (黒体・灰色体放射)
#   問い 1: 定数放射率 ε は色度を変えないか (分類 A 恒等)
#   問い 2: 調光すると色温度と色度はどう動くか (分類 A 恒等)
#   問い 3: RGB 3 波長サンプルで黒体の色をどこまで近似できるか (分類 E 近似)
#   等色関数: CIE 1931 2 度視野の解析近似 (Wyman, Sloan, Shirley 2013)
# ============================================================

h = 6.62607015e-34
c = 2.99792458e8
kB = 1.380649e-23
sigma_SB = 5.670374419e-8


def g(lam, mu, s_lo, s_hi):
    s = np.where(lam < mu, s_lo, s_hi)
    return np.exp(-0.5 * ((lam - mu) / s) ** 2)


def cmf(lam):
    x = (1.056 * g(lam, 599.8, 37.9, 31.0)
         + 0.362 * g(lam, 442.0, 16.0, 26.7)
         - 0.065 * g(lam, 501.1, 20.4, 26.2))
    y = 0.821 * g(lam, 568.8, 46.9, 40.5) + 0.286 * g(lam, 530.9, 16.3, 31.1)
    z = 1.217 * g(lam, 437.0, 11.8, 36.0) + 0.681 * g(lam, 459.0, 26.0, 13.8)
    return x, y, z


def planck_nm(lam_nm, T):
    # 分光放射輝度 B_lambda [W/(m^2 sr nm)]
    lam = lam_nm * 1e-9
    return (2 * h * c**2 / lam**5) / np.expm1(h * c / (lam * kB * T)) * 1e-9


def xyz_of(spd, lam):
    x, y, z = cmf(lam)
    return np.array([np.trapezoid(spd * x, lam),
                     np.trapezoid(spd * y, lam),
                     np.trapezoid(spd * z, lam)])


def xy_of(XYZ):
    s = XYZ.sum()
    return XYZ[0] / s, XYZ[1] / s


lam = np.arange(360.0, 831.0, 1.0)               # 色の計算用 (1 nm 格子)
lam_wide = np.geomspace(100.0, 1.0e6, 40000)     # エネルギー収支用 (100 nm - 1 mm)
T0 = 2856.0
spd0 = planck_nm(lam, T0)
XYZ0 = xyz_of(spd0, lam)
x0, y0 = xy_of(XYZ0)

# ---- 参考値: CIE 標準の光 A (2856 K の黒体) ----
xA_ref, yA_ref = 0.44757, 0.40745
dx_A = abs(x0 - xA_ref)
dy_A = abs(y0 - yA_ref)

# ---- ステファン・ボルツマン則: 全放射発散度 = sigma T^4 ----
M_wide = np.pi * np.trapezoid(planck_nm(lam_wide, T0), lam_wide)
M_exact = sigma_SB * T0**4
sb_err = abs(M_wide - M_exact) / M_exact

print("### 1. 黒体放射 2856 K (色は 1 nm 格子, CIE 1931 2 度の解析近似)")
print()
print("| 項目 | 値 |")
print("|---|---|")
print("| 温度 T | {:.0f} K |".format(T0))
print("| 色度 x (密積分) | {:.4f} |".format(x0))
print("| 色度 y (密積分) | {:.4f} |".format(y0))
print("| CIE 標準の光 A の基準値 (x, y) | ({:.5f}, {:.5f}) |".format(xA_ref, yA_ref))
print("| 基準値との差 (|dx|, |dy|) | ({:.4f}, {:.4f}) |".format(dx_A, dy_A))
print("| ステファン・ボルツマン則の相対誤差 (100 nm - 1 mm の対数格子) | {:.2e} |".format(sb_err))
print()

# ---- 問い 1: 定数放射率 ε は色度を変えない ----
eps_list = [0.1, 0.45, 1.0]
rows = []
for eps in eps_list:
    x, y = xy_of(xyz_of(eps * spd0, lam))
    rows.append((eps, x, y, abs(x - x0) + abs(y - y0)))
max_eps_shift = max(r[3] for r in rows)

print("### 2. 定数放射率の影響 (SPD を定数倍)")
print()
print("| 放射率 eps | x | y | 基準 (eps=1, 正規化前) との |dx|+|dy| |")
print("|---|---|---|---|")
for eps, x, y, d in rows:
    print("| {:.2f} | {:.6f} | {:.6f} | {:.2e} |".format(eps, x, y, d))
print()

# ---- 問い 3: 3 波長サンプル (RGB 各 1 点) との比較 ----
lam3 = np.array([450.0, 550.0, 610.0])
spd3 = planck_nm(lam3, T0)
x3, y3, z3 = cmf(lam3)
XYZ3 = np.array([np.sum(spd3 * x3), np.sum(spd3 * y3), np.sum(spd3 * z3)])
x3c, y3c = xy_of(XYZ3)
dxy3 = abs(x3c - x0) + abs(y3c - y0)
rel_xyz3 = float(np.max(np.abs(XYZ3 / XYZ3.sum() - XYZ0 / XYZ0.sum()) / (XYZ0 / XYZ0.sum())))

print("### 3. 3 波長サンプル (450, 550, 610 nm) による色度近似")
print()
print("| 項目 | 値 |")
print("|---|---|")
print("| 密積分の色度 (x, y) | ({:.4f}, {:.4f}) |".format(x0, y0))
print("| 3 点サンプルの色度 (x, y) | ({:.4f}, {:.4f}) |".format(x3c, y3c))
print("| 色度差 |dx|+|dy| | {:.4f} |".format(dxy3))
print("| 正規化 XYZ の最大相対誤差 | {:.1%} |".format(rel_xyz3))
print()

# ---- 問い 2: 調光 (放射電力比 p) と色温度 ----
# 灰色体の定常状態: eps*sigma*T^4 = P  =>  T = T0 * p^(1/4)
p_list = [1.00, 0.75, 0.50, 0.25, 0.10]
rows = []
for p in p_list:
    T = T0 * p**0.25
    XYZ = xyz_of(planck_nm(lam, T), lam)
    x, y = xy_of(XYZ)
    # 全波長の放射束 (可視域だけだと赤外へ逃げる分が落ちる)
    M = np.pi * np.trapezoid(planck_nm(lam_wide, T), lam_wide)
    # 可視域 (380-780 nm) の放射束割合
    P_total = sigma_SB * T**4 / np.pi
    P_vis = np.trapezoid(np.where((lam >= 380.0) & (lam <= 780.0), planck_nm(lam, T), 0.0), lam)
    rows.append((p, T, x, y, M, P_vis / P_total, abs(x - x0) + abs(y - y0)))
M1 = rows[0][4]
max_M_dev = max(abs((r[4] / M1) - r[0]) for r in rows)

print("### 4. 調光と色温度 (T = T0 * p^(1/4), 灰色体)")
print()
print("| 調光率 p | 温度 T [K] | x | y | 全放射束比 M(p)/M(1) | 可視域の放射束割合 | 基準との |dx|+|dy| |")
print("|---|---|---|---|---|---|---|")
for p, T, x, y, M, visf, d in rows:
    print("| {:.2f} | {:.1f} | {:.4f} | {:.4f} | {:.4f} | {:.2%} | {:.4f} |".format(
        p, T, x, y, M / M1, visf, d))
print()

# ---- 白熱灯 (2856 K 黒体) のエネルギー収支 ----
vis_mask = (lam >= 380.0) & (lam <= 780.0)
P_total0 = sigma_SB * T0**4 / np.pi
P_vis0 = np.trapezoid(np.where(vis_mask, spd0, 0.0), lam)
vis_frac0 = P_vis0 / P_total0
_, ybar, _ = cmf(lam)
K_rad = 683.0 * np.trapezoid(spd0 * ybar, lam) / P_total0

print("### 5. 白熱灯 (2856 K 黒体) のエネルギー収支")
print()
print("| 項目 | 値 |")
print("|---|---|")
print("| 可視域 (380-780 nm) の放射束割合 | {:.2%} |".format(vis_frac0))
print("| 放射の視感効率 (lm/W) | {:.1f} |".format(K_rad))
print()

# ---- assert ----
assert dx_A < 0.01 and dy_A < 0.01, "解析近似の色度は CIE 標準の光 A に近いこと"
assert sb_err < 1e-5, "全波長の格子積分はステファン・ボルツマン則に一致すること"
assert max_eps_shift < 1e-12, "定数放射率は色度を変えないこと"
assert max_M_dev < 1e-6, "全波長の放射束は調光率 p に比例すること"
assert rows[-1][2] > x0, "調光すると x が増える (赤い側へ動く) こと"
assert rows[-1][5] < rows[0][5], "調光すると可視域の放射束割合が下がること"
assert vis_frac0 < 0.15, "可視域の放射束割合は 15% 未満であること"
assert dxy3 > 0.01, "3 波長サンプルだけでは色度に無視できない誤差が出ること"

print("assert: すべて通過")
print("結論:")
print("  1. 定数放射率は色度を変えない (分類 A 恒等)。色度は温度だけで決まる。")
print("  2. 灰色体の調光では T = T0 * p^(1/4) で全放射束は p に比例する。暗くすると赤くなる。")
print("  3. 3 波長サンプルは色度差 {:.4f} で、色を決めるには粗すぎる (分類 E 近似)。".format(dxy3))
print("  4. 2856 K 黒体でも可視域は放射束の {:.2%} だけ。放射の視感効率は {:.1f} lm/W。".format(vis_frac0, K_rad))
