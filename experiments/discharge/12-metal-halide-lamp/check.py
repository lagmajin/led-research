# ============================================================
# 12-metal-halide-lamp: メタルハライド灯 (水銀 + 添加物の輝線の混合)
#
#   問い 1: 水銀の可視輝線に添加物の輝線 (In 451.1, Tl 535.0, Na 589.0/589.6 nm) を
#           混ぜると色度・色温度はどう動くか。1 元素だけ / 2 元素 / 3 元素でどう違うか
#   問い 2: In : Tl : Na の混合比を変えて、実ランプの 3 線ラジエータ (HPI-T、
#           色温度 4500 K、Ra 61-68) に合う白を出せるか
#   問い 3: 赤の輝線 (Dy 625.9 nm) を足すと物体色のずれ (ΔE*ab、8 パッチ) は減るか。
#           CRI の目安として 3 線 (Ra 61) と Dy (Ra 85) の差と同じ向きになるか
#
#   前提:
#   - 等色関数は Wyman, Sloan, Shirley (2013) の解析近似。輝線は波長でのデルタ関数。
#   - 水銀のバッファー輝線の相対エネルギーは 08 と同じ JOSA 56, 1693 Table I
#     (400 W ランプ、404.7 = 1.00): 404.7: 1.00、435.8: 1.23、546.1: 1.70、578.0: 1.05。
#   - 添加物の輝線: In I 451.1 nm、Tl I 535.0 nm、Na I 589.0 / 589.6 nm (D2:D1 = 2:1)、
#     Dy 625.9 nm。水銀と添加物の元素ごとの相対強度は放電条件・蒸気圧・管壁温度で
#     大きく変わるので、ここでは「添加物の可視放射の合計 = a × 水銀の可視放射」とし、
#     元素の間の比 f_in : f_tl : f_na (合計 1) を振る。a = 1 を基準にする。
#   - 実ランプ (Philips 照明マニュアル、SLL Lighting Handbook、EERE HID workshop 2005、
#     LBNL Max Tech and Beyond 2012):
#       3 線ラジエータ In-Tl-Na (HPI-T): 4500 K、Ra 61-68、69-79 lm/W
#       Sc-Na: 3800 K、Ra 56、72-85 lm/W
#       Dy (Dy-Tl-Na など): 5250-5600 K、Ra 85-86、80 lm/W
#       CMH (セラミック): 4100 K、Ra 80-95、87-94 lm/W
#     メタルハライド全体: 色温度 2900-5200 K、CRI 60-75 (標準) / 80-95 (CMH)、
#     発光効率 56-110 lm/W (FHWA Module 2)。
#   - 物体色: 09 と同じ 8 つのガウス型反射率 (中心 450-625 nm、σ = 25 nm、
#     ρ = 0.05 + 0.8 g)。CIELAB の白は各照明の XYZ。基準は 4000 K 黒体。
#     ΔE*ab は CRI そのものではないが、演色性の目安 (小さいほど良い)。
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
    wl = np.array([l[0] for l in lines], dtype=float)
    w = np.array([l[1] for l in lines], dtype=float)
    _, y, _ = cmf(wl)
    return 683.0 * float((w * y).sum() / w.sum())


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


HG = [(404.7, 1.00), (435.8, 1.23), (546.1, 1.70), (578.0, 1.05)]
DY_LAM = 625.9


def mh_lines(f_in, f_tl, f_na, a=1.0, r_dy=0.0):
    """水銀 + 添加物 (In, Tl, Na, Dy) のデルタ輝線。f_in + f_tl + f_na = 1。"""
    w_na = a * f_na
    lines = list(HG) + [(451.1, a * f_in), (535.0, a * f_tl),
                        (589.0, w_na * 2.0 / 3.0), (589.6, w_na * 1.0 / 3.0),
                        (DY_LAM, a * r_dy)]
    return lines


# ---------------- 1. 1 元素・2 元素・3 元素の混合 ----------------
print("### 1. 添加物を混ぜたときの色 (a = 1、水銀の可視放射と同じエネルギーの添加物)")
print()
print("| 添加物 | f_in : f_tl : f_na | x | y | 色温度 (McCamy) [K] | 線形 RGB (Y = 1) | K [lm/W_rad] |")
print("|---|---|---|---|---|---|---|")
mixes = [
    ("なし (水銀のみ)", (0.0, 0.0, 0.0)),
    ("In のみ", (1.0, 0.0, 0.0)),
    ("Tl のみ", (0.0, 1.0, 0.0)),
    ("Na のみ", (0.0, 0.0, 1.0)),
    ("In + Tl", (0.5, 0.5, 0.0)),
    ("In + Na", (0.5, 0.0, 0.5)),
    ("Tl + Na", (0.0, 0.5, 0.5)),
    ("In + Tl + Na", (1.0 / 3, 1.0 / 3, 1.0 / 3)),
]
mix_rows = {}
for name, (fi, ft, fn) in mixes:
    lines = mh_lines(fi, ft, fn, a=1.0)
    X = xyz_lines(lines)
    x, y = xy_of(X)
    mix_rows[name] = (x, y, cct_mccamy(x, y))
    rgb = RGB_FROM_XYZ @ (X / X[1])
    print(f"| {name} | {fi:.2f} : {ft:.2f} : {fn:.2f} | {x:.4f} | {y:.4f} | {cct_mccamy(x, y):.0f} | {fmt(rgb)} | {K_rad_lines(lines):.0f} |")
print()
print("水銀だけでは青緑 (0.2947, 0.3856、08) だが、In (青 451 nm)・Tl (緑 535 nm)・")
print("Na (黄 589 nm) を混ぜると白に近づく。1 元素だけでは色が偏る。")
print()
assert mix_rows["なし (水銀のみ)"][0] < 0.32
assert abs(mix_rows["In + Tl + Na"][0] - 0.33) < 0.08
assert mix_rows["In + Tl + Na"][1] > 0.30

# ---------------- 2. 混合比を振って 4500 K に合わせる ----------------
def mean_dE(lines):
    illuminant = xyz_lines(lines)
    rho = np.array([0.05 + 0.8 * g(LAM, c0, 25.0) for c0 in centers])
    BB = xyz_grid(planck_nm(LAM, 4000.0))
    rho_l = np.array([0.05 + 0.8 * g(np.array([l[0] for l in lines]), c0, 25.0)
                      for c0 in centers])  # (8, n_lines)
    dE = []
    for k in range(len(centers)):
        n_lines = len(lines)
        Xp = np.zeros(3)
        for j in range(n_lines):
            lam_j = np.array([lines[j][0]])
            wj = lines[j][1] * rho_l[k, j]
            xj, yj, zj = [float(v[0]) for v in cmf(lam_j)]
            Xp += wj * np.array([xj, yj, zj])
        X_bb = xyz_grid(planck_nm(LAM, 4000.0) * rho[k])
        dE.append(np.linalg.norm(lab(X_bb, BB) - lab(Xp, illuminant)))
    return float(np.mean(dE))


centers = np.array([450.0, 475.0, 500.0, 525.0, 550.0, 575.0, 600.0, 625.0])
print("### 2. In : Tl = 1 : 1 のまま Na の比 f_na と添加物の合計 a を振り、4500 K に合わせる")
print()
print("| f_in : f_tl : f_na | a (最寄り) | x | y | 色温度 [K] |")
print("|---|---|---|---|---|")
best = None
for fna in np.round(np.arange(0.40, 0.96, 0.05), 2):
    rem = 1.0 - fna
    fi, ft = 0.5 * rem, 0.5 * rem
    local = None
    for a in np.round(np.arange(0.5, 4.01, 0.05), 2):
        lines = mh_lines(fi, ft, fna, a=a)
        X = xyz_lines(lines)
        x, y = xy_of(X)
        T = cct_mccamy(x, y)
        if local is None or abs(T - 4500.0) < local[0]:
            local = (abs(T - 4500.0), float(a), x, y, T)
    print(f"| {fi:.2f} : {ft:.2f} : {fna:.2f} | {local[1]:.2f} | {local[2]:.4f} | {local[3]:.4f} | {local[4]:.0f} |")
    if best is None or local[0] < best[0]:
        best = (local[0], float(fna), fi, ft, local[1], local[2], local[3], local[4])
best_err, best_fna, best_fi, best_ft, best_a, bx, by, bT = best
best_lines = mh_lines(best_fi, best_ft, best_fna, a=best_a)
bde = mean_dE(best_lines)
print()
print(f"4500 K に最も近いのは In : Tl : Na = {best_fi:.2f} : {best_ft:.2f} : {best_fna:.2f}、"
      f"a = {best_a:.2f}: ({bx:.4f}, {by:.4f})、{bT:.0f} K。")
print(f"このとき 8 パッチの ΔE*ab 平均は {bde:.1f} (水銀のみは {mean_dE(HG):.1f})。")
print()
assert 4350.0 < bT < 4650.0
assert bde < mean_dE(HG)

# ---------------- 3. 赤の輝線 Dy 625.9 nm を足す ----------------
print("### 3. 3 線の白 (上の混合比 a = {:.2f}) に赤 Dy 625.9 nm を足す (r_dy = 添加物の可視放射に対する比)".format(best_a))
print()
print("| r_dy | x | y | 色温度 [K] | ΔE*ab 平均 (8 パッチ) |")
print("|---|---|---|---|---|")
des = []
for r_dy in (0.0, 0.15, 0.30, 0.45, 0.60):
    lines = mh_lines(best_fi, best_ft, best_fna, a=best_a, r_dy=r_dy)
    X = xyz_lines(lines)
    x, y = xy_of(X)
    T = cct_mccamy(x, y)
    de = mean_dE(lines)
    des.append(de)
    print(f"| {r_dy:.2f} | {x:.4f} | {y:.4f} | {T:.0f} | {de:.1f} |")
print()
print(f"赤を足すと色温度が下がり、ΔE*ab は {des[0]:.1f} → {des[-1]:.1f} と減る。")
print("実ランプでも 3 線 (In-Tl-Na、Ra 61-68) より Dy 入り (Ra 85-86) のほうが演色性が高い")
print("(SLL Lighting Handbook)。赤の輝線が演色性を決める向きは、モデルと実ランプで一致する。")
print()
assert des[-1] < des[0]
assert all(des[i] > des[i + 1] for i in range(len(des) - 1))

# ---------------- 4. 実ランプの公表値 (参照表) ----------------
print("### 4. 実ランプの公表値 (参照)")
print()
print("| 種類 | 色温度 [K] | Ra (CRI) | 効率 [lm/W] |")
print("|---|---|---|---|")
print("| 3 線 In-Tl-Na (HPI-T) | 4500 | 61-68 | 69-79 |")
print("| Sc-Na (HPI) | 3800-4100 | 56-68 | 72-85 |")
print("| Dy 入り (Dy-Tl-Na など) | 5250-5600 | 85-86 | 80 |")
print("| CMH (セラミック) | 4100 | 80-95 | 87-94 |")
print("| メタルハライド全体 (FHWA) | 2900-5200 | 60-75 (CMH 80-95) | 56-110 |")
print()
print("assert: すべて通過")
