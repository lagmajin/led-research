# ============================================================
# 14-gas-mantle-lamp: ガス灯・ガスマントル (選択放射体の熱放射 + 炎)
#
#   問い 1: ガスマントル (ThO2 + 1% CeO2) を「可視で高放射率・赤外で低放射率」の選択
#           放射体とすると、色度は可視の放射率に依らず黒体のままか (分類 A の予想)
#   問い 2: 選択放射で K_rad (放射束あたりの視感効率) は黒体の何倍になるか。実ランプの
#           発光効率 2.2 lm/W から、燃焼熱→放射の効率はいくらと出るか
#   問い 3: マントルのない青いガス炎は、マントルに比べて何倍暗いか
#
#   前提:
#   - 等色関数は Wyman, Sloan, Shirley (2013) の解析近似。黒体は LAM (360-830 nm、0.5 nm)、
#     全放射は 0.01 µm-1 mm の対数格子で出す。
#   - マントルの放射率: 可視 (380-780 nm) で ε_vis = 0.6、それ以外 (赤外) で ε_ir = 0.15
#     の階段型。希土類・アクチノイド酸化物は赤外の放射率が低く可視の放射率が高い
#     (Wikipedia「Gas mantle」)。実際の ε(λ) はもっとなだらかに変わるので、この 2 つは
#     代表値。ε_vis を 0.4-0.8 に振って色度が変わらないことを確かめる。
#   - 温度 T は 2000 K を代表値とし、2400 K・2800 K も比べる。可視の中で ε が一様なら
#     色度は黒体と同じなので、実測の色温度 (灯油マントル 2830 K、ガソリンマントル
#     2760 K、World Bank レポート 2000) は T ≈ 2800 K に対応する。
#   - 実ランプ効率: ガスマントル 2.2 lm/W (Comptes Rendus Physique 2018)、灯油・ガソリン
#     マントル 0.8-1.2 lm/W (World Bank 2000)。
#   - 開放ガス炎とマントルの可視効率: Luckiesh「Artificial Light」の表で「開放ガス炎
#     0.04%、白熱ガスマントル 0.19%」(燃焼熱に対する可視光の割合)。
#   - K_rad は放射束あたり [lm/W_rad]。実ランプの lm/W は K_rad × η_rad (燃焼熱→放射) で、
#     η_rad は実測の lm/W から逆算する。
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


LAM = np.arange(360.0, 830.5, 0.5)
E_VIS = 0.6
E_IR = 0.15


def eps_mantle(lam_nm, e_vis=E_VIS, e_ir=E_IR):
    return np.where((lam_nm >= 380.0) & (lam_nm <= 780.0), e_vis, e_ir)


def xy_of(XYZ):
    s = XYZ.sum()
    return XYZ[0] / s, XYZ[1] / s


def cct_mccamy(x, y):
    n = (x - 0.3320) / (y - 0.1858)
    return -437.0 * n**3 + 3601.0 * n**2 - 6861.0 * n + 5514.31


def xyz_spd(spd):
    x, y, z = cmf(LAM)
    return np.array([np.trapezoid(spd * x, LAM),
                     np.trapezoid(spd * y, LAM),
                     np.trapezoid(spd * z, LAM)])


# 全放射輝度 M = ∫ ε B dλ (B は分光放射輝度 [W/(m² sr µm)]。黒体なら σT⁴/π)
# 0.01 µm-1 mm の対数格子
lam_um = np.logspace(-2, 3, 40001)
lam_nm_wide = lam_um * 1e3
lam_m = lam_um * 1e-6


def planck_um(T):
    expo = np.minimum(h * c / (lam_m * kB * T), 700.0)
    return (2 * h * c**2 / lam_m**5) / np.expm1(expo) * 1e-6


def M_rad(T, e_vis=E_VIS, e_ir=E_IR):
    B = planck_um(T) * eps_mantle(lam_nm_wide, e_vis, e_ir)
    return float(np.trapezoid(B, lam_um))


def mantle_xyz(T, e_vis=E_VIS, e_ir=E_IR):
    return xyz_spd(planck_nm(LAM, T) * eps_mantle(LAM, e_vis, e_ir))


def K_rad(T, e_vis=E_VIS, e_ir=E_IR):
    return 683.0 * mantle_xyz(T, e_vis, e_ir)[1] / M_rad(T, e_vis, e_ir)


def K_rad_bb(T):
    return 683.0 * xyz_spd(planck_nm(LAM, T))[1] / (sigma * T**4 / np.pi)


# ---------------- 1. 可視の放射率は色度を変えない (分類 A) ----------------
print("### 1. 選択放射体の色度 (T = 2000 K、ε_ir = 0.15、ε_vis を振る)")
print()
print("| ε_vis | x | y | 色温度 (McCamy) [K] | 黒体との色度差 |")
print("|---|---|---|---|---|")
X_bb = xyz_spd(planck_nm(LAM, 2000.0))
x_bb, y_bb = xy_of(X_bb)
xys = []
for ev in (0.4, 0.6, 0.8):
    X = mantle_xyz(2000.0, e_vis=ev)
    x, y = xy_of(X)
    xys.append((x, y))
    print(f"| {ev:.1f} | {x:.4f} | {y:.4f} | {cct_mccamy(x, y):.0f} | {np.hypot(x - x_bb, y - y_bb):.2e} |")
print()
print(f"可視 (380-780 nm) の中で ε が一様なら、XYZ は全部 ε_vis 倍になるだけで色度は変わらない")
print(f"(黒体 2000 K の xy = ({x_bb:.4f}, {y_bb:.4f})、McCamy {cct_mccamy(x_bb, y_bb):.0f} K と同じ;"
      f" 端の bin 360-380 / 780-830 nm の分だけ 1e-6 の差)。")
print("赤外の ε_ir を下げても可視の XYZ には入らないので、色は黒体のまま (分類 A)。")
print()
assert np.allclose([xys[0][0], xys[0][1]], [xys[1][0], xys[1][1]], rtol=0, atol=5e-6)
assert np.allclose([xys[1][0], xys[1][1]], [xys[2][0], xys[2][1]], rtol=0, atol=5e-6)
assert abs(xys[1][0] - x_bb) < 5e-6 and abs(xys[1][1] - y_bb) < 5e-6

# ---------------- 2. K_rad と実ランプ効率 ----------------
print("### 2. 選択放射 (ε_vis = 0.6、ε_ir = 0.15) の K_rad と、2.2 lm/W に必要な η_rad")
print()
print("| T [K] | x | y | 色温度 [K] | K_rad マントル [lm/W_rad] | K_rad 黒体 [lm/W_rad] | 比 | η_rad = 2.2 / K |")
print("|---|---|---|---|---|---|---|---|")
for T in (2000.0, 2400.0, 2800.0):
    X = mantle_xyz(T)
    x, y = xy_of(X)
    K = K_rad(T)
    Kb = K_rad_bb(T)
    print(f"| {T:.0f} | {x:.4f} | {y:.4f} | {cct_mccamy(x, y):.0f} | {K:.1f} | {Kb:.1f} | {K / Kb:.2f} | {2.2 / K:.1%} |")
print()
K2000 = K_rad(2000.0)
Kb2000 = K_rad_bb(2000.0)
print(f"2000 K で K_rad は黒体の {K2000 / Kb2000:.2f} 倍 ({Kb2000:.1f} → {K2000:.1f} lm/W_rad)。")
print(f"実ランプ 2.2 lm/W には、燃焼熱の {2.2 / K2000:.0%} が放射になればよい (残りは排ガスと")
print("対流で失われる)。温度が上がると K_rad はさらに増え、必要な η_rad は下がる。")
print(f"実測の色温度 2760-2830 K は、可視の ε が一様なら T ≈ 2800 K に対応する。")
print()
assert 2.0 < K2000 / Kb2000 < 6.0
assert K_rad(2400.0) > K_rad(2000.0) > 0
assert 0.05 < 2.2 / K2000 < 0.6
assert 2500.0 < cct_mccamy(*xy_of(mantle_xyz(2800.0))) < 3100.0

# ---------------- 3. マントルなしの開放ガス炎 ----------------
print("### 3. 開放ガス炎 (マントルなし)")
print()
frac_arc = 0.0004
frac_mantle = 0.0019
print("| 光源 | 燃焼熱に対する可視光の割合 |")
print("|---|---|")
print(f"| 開放ガス炎 (青い化学発光) | {frac_arc:.2%} |")
print(f"| 白熱ガスマントル | {frac_mantle:.2%} |")
print()
print(f"マントルは炎の {frac_mantle / frac_arc:.2f} 倍明るい (Luckiesh「Artificial Light」)。")
print("炎の青は CH (431 nm) と C2 スワンバンド (516, 560 nm) の化学発光で、")
print("マントルの連続熱放射とは別の仕組み。")
print()
assert frac_mantle / frac_arc > 3.0
print("assert: すべて通過")
