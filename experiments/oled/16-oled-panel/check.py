# ============================================================
# 16-oled-panel: 有機 EL (OLED) 照明 — 広い 3 バンドの白色発光と面光源
#
#   問い 1: 青色 (460 nm)・緑 (540 nm)・赤 (615 nm) の広いガウス 3 本で、3000 K の白を
#           作る混合比はいくらか。K_rad と 8 パッチの ΔE*ab はいくらか
#   問い 2: 蛍光 (一重項 25%) と燐光 (三重項 100%) の違いは発光効率に何倍の差になるか
#   問い 3: 実測の OLED パネル (7 枚) で Φ = π A L は合うか (ランバート面光源か)
#
#   前提:
#   - 等色関数は Wyman, Sloan, Shirley (2013) の解析近似。LAM = 360-830 nm、0.5 nm。
#   - 白色 OLED の発光体: 青色 (ピーク 460 nm、σ 25 nm)、緑 (540 nm、σ 35 nm)、
#     赤 (615 nm、σ 25 nm) のガウス 3 本。重み w_b + w_g + w_r = 1。
#     (実際の WOLED は青色蛍光 + 緑・赤リン光などの組み合わせで、バンドはもっと広いこともある)
#   - 3000 K の目標色度は 3000 K 黒体の xy。混合比は 0.01 刻みの格子で最も近いものを探す。
#   - 励起子の統計: 電気励起では一重項 25%・三重項 75%。蛍光材料は一重項だけ発光するので
#     内部の exciton 利用効率は 25%、燐光材料は三重項も光るので 100% (4 倍)。
#     出典: MDPI Electronics 13, 1299 (2024)「Overcoming Challenges in OLED Technology
#     for Lighting Solutions」。
#   - 実測パネル (DTU「OLEDs - State of the art report」2024 Table 9 の 7 枚):
#     発光面積 (mm), 光束 (lm), 色温度 (K), 消費電力 (W), 効率 (lm/W), 輝度 (cd/m²), Ra。
#     パネルの発光面は「ほぼ完全なランバート」(同レポート)。
#   - 物体色: 09 と同じ 8 パッチ (中心 450-625 nm、σ 25 nm、ρ = 0.05 + 0.8 g)。
#     CIELAB の白は照明の XYZ。基準は 3000 K 黒体。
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


BANDS = [(460.0, 25.0), (540.0, 35.0), (615.0, 25.0)]


def oled_spd(w_b, w_g, w_r):
    spd = np.zeros_like(LAM)
    for w, (lam0, sig) in zip((w_b, w_g, w_r), BANDS):
        bg = g(LAM, lam0, sig)
        spd += w * bg / np.trapezoid(bg, LAM) * 100.0   # 各バンドの面積 = w × 100
    return spd


BB3000 = xyz_grid(planck_nm(LAM, 3000.0))
x_t, y_t = xy_of(BB3000)
centers = np.array([450.0, 475.0, 500.0, 525.0, 550.0, 575.0, 600.0, 625.0])
rho = np.array([0.05 + 0.8 * g(LAM, c0, 25.0) for c0 in centers])

# ---------------- 1. 3 バンドの混合比を 3000 K に合わせる ----------------
print("### 1. 3 バンド (460, 540, 615 nm) の混合比を 3000 K の白に合わせる")
print()
print(f"目標: 3000 K 黒体 xy = ({x_t:.4f}, {y_t:.4f})")
print()
best = None
for wb_i in range(0, 61):
    for wg_i in range(0, 61 - wb_i):
        wr_i = 60 - wb_i - wg_i
        wb, wg, wr = wb_i / 60.0, wg_i / 60.0, wr_i / 60.0
        spd = oled_spd(wb, wg, wr)
        X = xyz_grid(spd)
        x, y = xy_of(X)
        d = np.hypot(x - x_t, y - y_t)
        if best is None or d < best[0]:
            best = (d, wb, wg, wr, x, y, spd)
d_best, wb, wg, wr, x_b, y_b, spd_b = best
X_b = xyz_grid(spd_b)
K_b = 683.0 * X_b[1] / np.trapezoid(spd_b, LAM)
print("| w_b : w_g : w_r | x | y | 色度差 | 色温度 [K] | K_rad [lm/W_rad] |")
print("|---|---|---|---|---|---|")
print(f"| {wb:.2f} : {wg:.2f} : {wr:.2f} | {x_b:.4f} | {y_b:.4f} | {d_best:.4f} | "
      f"{cct_mccamy(x_b, y_b):.0f} | {K_b:.1f} |")
print()
print(f"混合比 {wb:.2f} : {wg:.2f} : {wr:.2f} で 3000 K 黒体に色度差 {d_best:.4f} で一致。"
      f" K_rad = {K_b:.1f} lm/W_rad。")
print()
assert d_best < 0.01
assert 2900.0 < cct_mccamy(x_b, y_b) < 3100.0

# ΔE*ab (8 パッチ) と蛍光/燐光の差
dEs = []
for k in range(len(centers)):
    Xp = xyz_grid(spd_b * rho[k])
    dEs.append(float(np.linalg.norm(lab(Xp, X_b) - lab(xyz_grid(planck_nm(LAM, 3000.0) * rho[k]), BB3000))))
print("### 2. 8 パッチの ΔE*ab と、蛍光 / 燐光の効率差")
print()
print("| 量 | 値 |")
print("|---|---|")
print(f"| ΔE*ab 平均 (3000 K 黒体との比較) | {np.mean(dEs):.1f} |")
print(f"| ΔE*ab 最大 | {np.max(dEs):.1f} |")
print(f"| 蛍光の励起子利用効率 (一重項のみ) | 25% |")
print(f"| 燐光の励起子利用効率 (一重項 + 三重項) | 100% |")
print(f"| 燐光 / 蛍光の効率比 | {1.0 / 0.25:.1f} |")
print()
print(f"広い 3 バンドの白は ΔE*ab 平均 {np.mean(dEs):.1f} で、蛍光灯の 3 バンド (02) に近い。")
print("同じ電流で燐光は蛍光の 4 倍の光が出るので、燐光材料が OLED 照明の効率を決める。")
print()
assert 2.0 < np.mean(dEs) < 40.0

# ---------------- 3. 実測 OLED パネル 7 枚で Φ = π A L を確かめる ----------------
panels = [
    ("Kaneka", 80.0, 80.0, 56.5, 3038, 1.83, 30.9, 3025, 94.5),
    ("LG", 53.0, 53.0, 19.1, 2754, 0.39, 49.0, 2536, 90.9),
    ("OLEDWorks 円形", None, None, 204.2, 2951, 2.85, 71.6, 8976, 90.1),
    ("Kaneka 細長", 15.0, 137.0, 18.5, 3008, 0.61, 30.2, 2757, 92.8),
    ("OLEDWorks 102", 102.0, 102.0, 276.4, 3085, 5.61, 49.3, 8126, 90.7),
    ("OLEDWorks 102 高色温", 102.0, 102.0, 242.4, 4039, 5.90, 41.1, 6861, 91.3),
    ("OLEDWorks 46×221", 46.0, 221.0, 297.6, 3093, 5.70, 52.2, 8419, 85.2),
]
# OLEDWorks 円形の直径は公表されていないので、光束と輝度から面積を逆算して表に注記
print("### 3. 実測 OLED パネル 7 枚 (DTU 2024): Φ = π A L と効率")
print()
print("| パネル | 面積 [m²] | Φ 実測 [lm] | Φ = πAL [lm] | 差 | 効率 (実測 / ΦW から) [lm/W] | L [cd/m²] | Ra |")
print("|---|---|---|---|---|---|---|---|")
max_rel = 0.0
for name, w_mm, h_mm, phi, cct, W, eff, L, ra in panels:
    if w_mm is None:
        A = phi / (np.pi * L)
        diff_s = "(面積は Φ/(πL) で逆算)"
        rel = 0.0
    else:
        A = (w_mm * 1e-3) * (h_mm * 1e-3)
        phi_geom = np.pi * A * L
        rel = abs(phi_geom - phi) / phi
        max_rel = max(max_rel, rel)
        diff_s = f"{rel:+.1%}"
    print(f"| {name} | {A:.5g} | {phi:.1f} | {np.pi * A * L:.1f} | {diff_s} | "
          f"{phi / W:.1f} / {eff:.1f} | {L:.0f} | {ra:.1f} |")
print()
print(f"6 枚の四角いパネルで Φ の相対差の最大 {max_rel:.1%}。発光面がほぼ完全なランバート面")
print("(DTU レポート) なので、Φ = π A L がそのまま使える。")
print("輝度は 2500-9000 cd/m² で、シーリングライト (7.4e3) なみ。目に映るとまぶしいので、")
print("照明では拡散カバーや間接照明にする。")
print()
assert max_rel < 0.20
print("assert: すべて通過")
