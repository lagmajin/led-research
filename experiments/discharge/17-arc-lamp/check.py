# ============================================================
# 17-arc-lamp: アーク灯 (炭素アークのクレーター黒体 + CN/C2 バンド、輝度と全光束)
#
#   問い 1: 炭素アークの陽極クレーター (黒体 3800 K) の色度・色温度・輝度は、
#           実測の色温度と輝度 (80,000-90,000 cd/in²) に合うか
#   問い 2: クレーター光に CN バイオレットバンド (388.3 nm) と C2 スワンバンド
#           (516.5 nm) を足すと色度・色温度はどう動くか
#   問い 3: 実測の効率 4-8 lm/W とクレーター輝度から、発光面積 (クレーター径) と
#           全光束を出せるか。高輝度アーク (1200 cd/mm²) の全光束はいくらか
#
#   前提:
#   - 等色関数は Wyman, Sloan, Shirley (2013) の解析近似 (360-830 nm)。
#   - 炭素アークの陽極クレーターは 3000-42000 Å で黒体 3800 K に近い (JOSA 52, 1156)。
#     明るさ温度 3800 K ±20 K。色温度は固体炭素 3780 K、芯入り炭素 3420 K (NBS 1922)。
#     高輝度アーク (strong arc) はスクリーン上の色温度 5100-5600 K (ship carbon manual)、
#     可視の分光は黒体 ~7000 K に似て、全放射は黒体 5400 K 相当 (JOSA 44, 1)。
#   - アークの蒸気は CN バイオレットバンド (388.3 nm、0-0 バンド) と C2 スワンバンド
#     (473.7, 516.5, 563.5 nm) を出す (NASA NTRS、JOSA 52、Berkeley CN 研究)。
#     バンドは 1 本のガウス型デルタ線として足し、可視の Y に対する割合 f で振る。
#   - 低輝度アーク (open arc): 効率 4-8 lm/W、500 W で最大 ~4000 lm。探照灯の
#     クレーター輝度 80,000-90,000 cd/in² (Luckiesh「Artificial Light」)。
#     1 in² = 6.4516e-4 m²。高輝度アーク: ピーク >1600 cd/mm²、平均 ~1200 cd/mm²、
#     クレーター径 11 mm (JOSA 44, 1)。
#   - 黒体の XYZ は LAM (360-830 nm、0.5 nm) の数値積分。K_rad は放射束あたり。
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
    return (2 * h * c**2 / lam**5) / np.expm1(np.minimum(h * c / (lam * kB * T), 700.0)) * 1e-9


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
    Y = 683.0 * xyz_grid(planck_nm(LAM, T))[1]
    M = 5.670374419e-8 * T**4 / np.pi
    return Y / M


def fmt(v):
    return "(" + ", ".join(f"{float(x):.4g}" for x in v) + ")"


IN2 = 6.4516e-4  # m²

# ---------------- 1. クレーター黒体 (3800 K ほか) ----------------
print("### 1. クレーターの黒体 (固体炭素 3800 K、芯入り 3420 K、高輝度 5100/5600 K)")
print()
print("| T [K] | x | y | 色温度 (McCamy) [K] | K_rad [lm/W_rad] | 輝度 [cd/m²] | 輝度 [cd/in²] |")
print("|---|---|---|---|---|---|---|")
rows1 = []
for T in (3420.0, 3800.0, 5100.0, 5600.0):
    X = xyz_grid(planck_nm(LAM, T))
    x, y = xy_of(X)
    Y = 683.0 * X[1]
    cc = cct_mccamy(x, y)
    rows1.append((T, x, y, cc, K_rad_bb(T), Y))
    print(f"| {T:.0f} | {x:.4f} | {y:.4f} | {cc:.0f} | {K_rad_bb(T):.1f} | {Y:.3g} | {Y * IN2:.0f} |")

Y3800 = rows1[1][5]
print()
print(f"3800 K 黒体の輝度 {Y3800:.3g} cd/m² = {Y3800 * IN2:.0f} cd/in²。")
print("探照灯の炭素アークの実測 80,000-90,000 cd/in² (Luckiesh) と同じ桁で、")
print(f"比は {Y3800 * IN2 / 90000:.2f}-{Y3800 * IN2 / 80000:.2f}。クレーターは 3800 K 黒体としてよい。")
print("高輝度アーク (5100-5600 K) はクレーター温度が上がったもので、可視は 7000 K 黒体に")
print("似る (JOSA 44)。McCamy の色温度は 3800 K 付近で T とほぼ一致する ({:.0f} K)。".format(
    rows1[1][3]))
print()
assert 3400 < rows1[1][3] < 4000, "3800 K 黒体の McCamy 色温度は 3800 K の近く"
assert 5.0e4 < Y3800 * IN2 < 1.5e5, "3800 K 黒体の輝度は探照灯実測 (8-9e4 cd/in²) と同じ桁"
assert 1.0 < Y3800 * IN2 / 90000 < 1.8, "輝度は実測の 1-1.8 倍"

# ---------------- 2. CN / C2 バンドを足す ----------------
T0 = 3800.0
B0 = planck_nm(LAM, T0)
X0 = xyz_grid(B0)
VIS = (LAM >= 380.0) & (LAM <= 780.0)
F_VIS = np.trapezoid(B0[VIS], LAM[VIS])


def band_spd(name):
    """CN: 388.3 nm (0-0) + 421.6 nm (0-1) のガウス 2 本 (σ 4 nm)。
    C2: スワンバンド 473.7, 516.5, 563.5 nm のガウス 3 本 (σ 15 nm)。"""
    if name == "CN":
        s = (g(LAM, 388.3, 4.0) + 0.5 * g(LAM, 421.6, 4.0))
    else:
        s = 0.5 * g(LAM, 473.7, 15.0) + g(LAM, 516.5, 15.0) + 0.8 * g(LAM, 563.5, 15.0)
    return s / np.trapezoid(s[VIS], LAM[VIS])


SPD_CN = band_spd("CN")
SPD_C2 = band_spd("C2")


def add_band(g_cn, g_c2):
    # バンドの SPD は可視 (380-780 nm) の積分が 1。可視の放射束の g 倍を足す
    return xyz_grid(B0 + F_VIS * (g_cn * SPD_CN + g_c2 * SPD_C2))


print("### 2. クレーター黒体 3800 K + CN バンド (388.3, 421.6 nm) + C2 バンド (473.7, 516.5, 563.5 nm)")
print()
print("| バンド | g (可視の放射束に対する割合) | x | y | 色温度 (McCamy) [K] |")
print("|---|---|---|---|---|")
rows2 = []
for name, gcn, gc2, fs in (("CN", 1, 0, (0.0, 0.01, 0.02, 0.05, 0.10)),
                           ("C2", 0, 1, (0.0, 0.01, 0.02, 0.05, 0.10)),
                           ("CN + C2", 0.5, 0.5, (0.0, 0.02, 0.05))):
    for f in fs:
        XYZ = add_band(gcn * f, gc2 * f)
        x, y = xy_of(XYZ)
        cc = cct_mccamy(x, y)
        rows2.append((name, f, x, y, cc))
        print(f"| {name} | {f:.2f} | {x:.4f} | {y:.4f} | {cc:.0f} |")

cn = [r for r in rows2 if r[0] == "CN"]
c2 = [r for r in rows2 if r[0] == "C2"]
print()
print("CN (388/422 nm) を足すと青紫が増え、色温度は {:.0f} → {:.0f} K と上がる (g = 0.10)。".format(
    cn[0][4], cn[-1][4]))
print("C2 (474/517/564 nm) を足すと緑が増え、y は {:.4f} → {:.4f} と上がる (色温度は {:.0f} → {:.0f} K)。".format(
    c2[0][3], c2[-1][3], c2[0][4], c2[-1][4]))
print("実際のアークは CN と C2 の両方が出るので、クレーターの色 (3800 K) から")
print("緑・紫側にずれる。芯入り (Sr など) では赤が増えて 3420 K 側に寄る (JOSA 44)。")
assert all(cn[i][4] < cn[i + 1][4] for i in range(len(cn) - 1)), "CN を足すと色温度は上がる"
assert all(c2[i][4] < c2[i + 1][4] for i in range(len(c2) - 1)), "C2 を足すと色温度は上がる"
assert c2[-1][3] > c2[0][3], "C2 (緑) を足すと y は上がる"
assert cn[-1][4] - cn[0][4] > 100, "CN 0.10 で色温度は 100 K 以上上がる"

# ---------------- 3. 効率と発光面積・全光束 ----------------
print()
print("### 3. クレーター面積と全光束")
print()
print("低輝度アーク: 500 W、効率 4-8 lm/W → Φ = 2000-4000 lm。L = 3800 K 黒体の輝度。")
print()
print("| Φ [lm] | L [cd/m²] | A = Φ/(π L) [mm²] | 等価直径 [mm] |")
print("|---|---|---|---|")
rows3 = []
for PHI in (2000.0, 4000.0):
    A = PHI / (np.pi * Y3800)
    D = 2.0 * np.sqrt(A / np.pi)
    rows3.append((PHI, A, D))
    print(f"| {PHI:.0f} | {Y3800:.3g} | {A * 1e6:.1f} | {D * 1e3:.1f} |")

L_HI = 1200.0 * 1e6  # cd/m² (1200 cd/mm²)
D_HI = 11.0e-3
A_HI = np.pi * (D_HI / 2) ** 2
PHI_HI = np.pi * A_HI * L_HI
print()
print(f"高輝度アーク (JOSA 44): 平均輝度 1200 cd/mm² = {L_HI:.1e} cd/m²、クレーター径 11 mm。")
print(f"発光面積 {A_HI * 1e6:.1f} mm²、全光束 Φ = π A L = {PHI_HI:.3g} lm (低輝度の {PHI_HI / 4000:.0f} 倍)。")
print("低輝度アークのクレーターは直径 {:.1f}-{:.1f} mm で、炭素棒 (6-12 mm) の先端の".format(
    rows3[0][2] * 1e3, rows3[1][2] * 1e3))
print("クレーターとして妥当な大きさ。")
assert 1.0 < rows3[0][2] * 1e3 < 6.0, "クレーター径は 1-6 mm"
assert rows3[0][2] < rows3[1][2], "Φ が大きいと面積も大きい"
assert PHI_HI > 1e5, "高輝度アークの全光束は 1e5 lm を超える"

print()
print("assert: すべて通過")
