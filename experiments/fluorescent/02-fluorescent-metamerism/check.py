import numpy as np

# ============================================================
# 02-fluorescent-metamerism: 蛍光灯 (放電輝線 + 蛍光体)
#   問い: 黒体 (白熱灯) と同じ XYZ を持つ蛍光灯スペクトルを作り、
#         物体の色が同じに見えるかを確かめる。
#   分類: D 不可 (反例: XYZ が一致しても物体色がずれる = メタメリズム)
#   等色関数: CIE 1931 2 度視野の解析近似 (Wyman, Sloan, Shirley 2013)
# ============================================================

h = 6.62607015e-34
c = 2.99792458e8
kB = 1.380649e-23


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


def lab_of(XYZ, white):
    t = XYZ / white
    eps = (6.0 / 29.0) ** 3
    f = np.where(t > eps, np.cbrt(t), t / (3.0 * (6.0 / 29.0) ** 2) + 4.0 / 29.0)
    L = 116.0 * f[1] - 16.0
    a = 500.0 * (f[0] - f[1])
    b = 200.0 * (f[1] - f[2])
    return np.array([L, a, b])


lam = np.arange(360.0, 831.0, 1.0)

# ---- 参照光源: 4000 K の黒体 (白熱灯の高温版) ----
T_ref = 4000.0
spd_ref = planck_nm(lam, T_ref)
XYZ_ref = xyz_of(spd_ref, lam)
xr, yr = xy_of(XYZ_ref)

# ---- 蛍光灯スペクトルのモデル ----
# 蛍光体: 青色・緑色・赤色の広帯域 3 バンド
P_blue = np.exp(-0.5 * ((lam - 450.0) / 22.0) ** 2)
P_green = np.exp(-0.5 * ((lam - 545.0) / 25.0) ** 2)
P_red = np.exp(-0.5 * ((lam - 610.0) / 30.0) ** 2)
# 水銀の輝線 (1 nm 格子なので 577+579 nm は 578 nm にまとめる)
Hg = np.zeros_like(lam)
for lam_k, a_k in [(404.7, 0.5), (435.8, 1.0), (546.1, 1.5), (578.0, 1.0)]:
    Hg += a_k * np.exp(-0.5 * ((lam - lam_k) / 0.8) ** 2)

basis_P = np.array([P_blue, P_green, P_red])
XYZ_P = np.array([xyz_of(p, lam) for p in basis_P]).T   # 3x3
XYZ_Hg = xyz_of(Hg, lam)

# 水銀輝線の Y 寄与を 25% に固定し、残りを蛍光体 3 バンドで厳密に合わせる。
share_Hg = 0.25
w_Hg = share_Hg * XYZ_ref[1] / XYZ_Hg[1]
w_P = np.linalg.solve(XYZ_P, XYZ_ref - w_Hg * XYZ_Hg)
assert np.all(w_P > 0.0), "蛍光体の重みがすべて正であること"

spd_fl = w_P[0] * P_blue + w_P[1] * P_green + w_P[2] * P_red + w_Hg * Hg
XYZ_fl = xyz_of(spd_fl, lam)
xf, yf = xy_of(XYZ_fl)

dxy = abs(xf - xr) + abs(yf - yr)
rel_xyz = float(np.max(np.abs(XYZ_fl - XYZ_ref) / XYZ_ref))
scale = float(np.max(w_P))

# ---- 物体色の比較: 8 枚の反射率 (単峰の滑らかな曲線) ----
centers = [430.0, 460.0, 490.0, 520.0, 545.0, 580.0, 610.0, 650.0]
white_ref = XYZ_ref.copy()
white_fl = XYZ_fl.copy()

rows = []
for ck in centers:
    Rk = 0.04 + 0.80 * np.exp(-0.5 * ((lam - ck) / 25.0) ** 2)
    Xr_k = xyz_of(spd_ref * Rk, lam)
    Xf_k = xyz_of(spd_fl * Rk, lam)
    lab_r = lab_of(Xr_k, white_ref)
    lab_f = lab_of(Xf_k, white_fl)
    d = lab_f - lab_r
    dE = float(np.sqrt(np.sum(d**2)))
    rows.append((ck, d[0], d[1], d[2], dE))

dE_mean = float(np.mean([r[4] for r in rows]))
dE_max = float(np.max([r[4] for r in rows]))
Ra_est = 100.0 - 4.6 * dE_mean

print("### 1. 2 つの光源 (XYZ を一致させた黒体と蛍光灯モデル)")
print()
print("| 項目 | 値 |")
print("|---|---|")
print("| 参照黒体の温度 | {:.0f} K |".format(T_ref))
print("| 参照黒体の色度 (x, y) | ({:.4f}, {:.4f}) |".format(xr, yr))
print("| 蛍光灯モデルの色度 (x, y) | ({:.4f}, {:.4f}) |".format(xf, yf))
print("| 色度差 |dx|+|dy| | {:.2e} |".format(dxy))
print("| 正規化 XYZ の最大相対誤差 | {:.2e} |".format(rel_xyz))
print("| 水銀輝線の Y 寄与 | {:.0%} |".format(share_Hg))
print("| 相対重み (青, 緑, 赤; 最大で正規化) | ({:.3f}, {:.3f}, {:.3f}) |".format(w_P[0] / scale, w_P[1] / scale, w_P[2] / scale))
print("| 水銀輝線の相対重み (最大蛍光体重みで正規化) | {:.3f} |".format(w_Hg / scale))
print()

print("### 2. 物体色のずれ (反射率ピーク付近, 各光源の白色で正規化した L*a*b*)")
print()
print("| 反射率ピーク [nm] | dL* | da* | db* | dE*ab |")
print("|---|---|---|---|---|")
for ck, dL, da, db, dE in rows:
    print("| {:.0f} | {:+.1f} | {:+.1f} | {:+.1f} | {:.1f} |".format(ck, dL, da, db, dE))
print()
print("| 項目 | 値 |")
print("|---|---|")
print("| 平均 dE*ab | {:.1f} |".format(dE_mean))
print("| 最大 dE*ab | {:.1f} |".format(dE_max))
print("| 簡易 CRI の目安 (100 - 4.6 * 平均 dE, 参考値) | {:.0f} |".format(Ra_est))
print()

assert dxy < 1e-9, "2 つの光源の色度は一致すること"
assert rel_xyz < 1e-9, "2 つの光源の XYZ は一致すること"
assert dE_mean > 2.0, "XYZ が同じでも物体色の平均ずれは 2 を超えること (反例)"
assert dE_max > 5.0, "特定の色では物体色のずれが 5 を超えること (反例)"

print("assert: すべて通過")
print("結論: 光源の XYZ を完全に一致させても (|dxy| = {:.1e}),".format(dxy))
print("      物体色は平均 dE*ab = {:.1f}、最大 {:.1f} ずれる。3 値 (XYZ/RGB) だけでは".format(dE_mean, dE_max))
print("      演色性を決められない (分類 D 不可、メタメリズムの反例)。")
