import numpy as np

# ============================================================
# 03-led-phosphor-pwm: 白色 LED (青色ポンプ + 蛍光体)
#   問い 1: 白色 LED の分光は何成分で表せるか (2 成分 vs 3 成分, 分類 E 近似)
#   問い 2: PWM 調光は色度を変えるか (分類 A 恒等)
#   問い 3: 電流/温度によるポンプ波長シフトは色度を変えるか (分類 B/E)
#   問い 4: 蛍光体変換のストークス損失はどれだけか (分類 A 恒等)
#   等色関数: CIE 1931 2 度視野の解析近似 (Wyman, Sloan, Shirley 2013)
# ============================================================

def g(lam, mu, s_lo, s_hi=None):
    if s_hi is None:
        s = s_lo
    else:
        s = np.where(lam < mu, s_lo, s_hi)
    return np.exp(-0.5 * ((lam - mu) / s) ** 2)


def cmf(lam):
    x = (1.056 * g(lam, 599.8, 37.9, 31.0)
         + 0.362 * g(lam, 442.0, 16.0, 26.7)
         - 0.065 * g(lam, 501.1, 20.4, 26.2))
    y = 0.821 * g(lam, 568.8, 46.9, 40.5) + 0.286 * g(lam, 530.9, 16.3, 31.1)
    z = 1.217 * g(lam, 437.0, 11.8, 36.0) + 0.681 * g(lam, 459.0, 26.0, 13.8)
    return x, y, z


def xyz_of(spd, lam):
    x, y, z = cmf(lam)
    return np.array([np.trapezoid(spd * x, lam),
                     np.trapezoid(spd * y, lam),
                     np.trapezoid(spd * z, lam)])


def xy_of(XYZ):
    s = XYZ.sum()
    return XYZ[0] / s, XYZ[1] / s


def cct_mccamy(x, y):
    n = (x - 0.3320) / (y - 0.1858)
    return -437.0 * n**3 + 3601.0 * n**2 - 6861.0 * n + 5514.31


lam = np.arange(360.0, 831.0, 1.0)

# ---- 参照スペクトル (合成した「実物らしい」白色 LED) ----
# 青色ポンプ: 中心 450 nm, sigma 11 nm (FWHM 25.9 nm)
# 蛍光体: 2 ローブ (545 nm と 615 nm)
P_SIGMA_PUMP = 11.0
P_CENTER_PUMP = 450.0
phos_ref = 0.6 * g(lam, 545.0, 40.0) + 0.4 * g(lam, 615.0, 55.0)


def pump_spd(center):
    return g(lam, center, P_SIGMA_PUMP)


def ref_spd(r, pump_center=P_CENTER_PUMP):
    return pump_spd(pump_center) + r * phos_ref


def chroma_y(r):
    return xy_of(xyz_of(ref_spd(r), lam))[1]


# 白色 (D65 の y = 0.3290) になる蛍光体比 r を二分法で求める
lo, hi = 0.01, 50.0
assert chroma_y(lo) < 0.3290 < chroma_y(hi), "r の範囲内に白色があること"
for _ in range(200):
    mid = 0.5 * (lo + hi)
    if chroma_y(mid) < 0.3290:
        lo = mid
    else:
        hi = mid
r_white = 0.5 * (lo + hi)
spd_white = ref_spd(r_white)
XYZ_white = xyz_of(spd_white, lam)
xw, yw = xy_of(XYZ_white)
CCT_white = cct_mccamy(xw, yw)


def fit_model(basis_list, target):
    M = np.array(basis_list).T
    coef, *_ = np.linalg.lstsq(M, target, rcond=None)
    fit = M @ coef
    rel_rms = float(np.sqrt(np.mean((fit - target) ** 2) / np.mean(target**2)))
    rel_max = float(np.max(np.abs(fit - target)) / np.max(target))
    x, y = xy_of(xyz_of(fit, lam))
    return coef, rel_rms, rel_max, x, y, cct_mccamy(x, y)


# ---- 問い 1: 非対称バンド 1 成分と対称バンド 1 成分の比較 ----
fit_asym = fit_model([pump_spd(450.0), g(lam, 555.0, 45.0, 75.0)], spd_white)
fit_sym = fit_model([pump_spd(450.0), g(lam, 560.0, 55.0)], spd_white)
dxy_asym = abs(fit_asym[3] - xw) + abs(fit_asym[4] - yw)
dxy_sym = abs(fit_sym[3] - xw) + abs(fit_sym[4] - yw)

print("### 1. 参照 LED スペクトルと 2 成分モデルのフィット (ポンプ + 蛍光体 1 バンド)")
print()
print("| 項目 | 値 |")
print("|---|---|")
print("| 青色ポンプ中心 (参照) | 450 nm (FWHM 25.9 nm) |")
print("| 蛍光体 (参照, 2 ローブ) | 0.6*G(545, 40) + 0.4*G(615, 55) |")
print("| 蛍光体比 r (白色に合わせる) | {:.4f} |".format(r_white))
print("| 参照の色度 (x, y) | ({:.4f}, {:.4f}) |".format(xw, yw))
print("| 参照の色温度 (McCamy 近似) | {:.0f} K |".format(CCT_white))
print()
print("| モデル | 蛍光体バンド | 相対 RMS 誤差 | 最大絶対誤差 (ピーク比) | 色度差 |dx|+|dy| | 色温度 [K] |")
print("|---|---|---|---|---|---|")
print("| 2 成分 | 非対称 G(555, 45, 75) | {:.1%} | {:.1%} | {:.4f} | {:.0f} |".format(
    fit_asym[1], fit_asym[2], dxy_asym, fit_asym[5]))
print("| 2 成分 | 対称 G(560, 55) | {:.1%} | {:.1%} | {:.4f} | {:.0f} |".format(
    fit_sym[1], fit_sym[2], dxy_sym, fit_sym[5]))
print()
print("| 項目 | 値 |")
print("|---|---|")
print("| 非対称の重み (ポンプ, 蛍光体) | ({:.4f}, {:.4f}) |".format(fit_asym[0][0], fit_asym[0][1]))
print("| 対称の重み (ポンプ, 蛍光体) | ({:.4f}, {:.4f}) |".format(fit_sym[0][0], fit_sym[0][1]))
print()

# ---- 問い 2: PWM 調光 (デューティ比 d で平均スペクトルを d 倍) ----
print("### 2. PWM 調光 (平均スペクトル = デューティ比 * 元のスペクトル)")
print()
print("| デューティ比 d | 色度差 |dx|+|dy| | 輝度比 (Y_d / Y_1) / d - 1 |")
print("|---|---|---|")
max_pwm_dxy = 0.0
max_pwm_Y = 0.0
for d in [0.05, 0.20, 0.50, 0.80, 1.00]:
    XYZ_d = xyz_of(d * spd_white, lam)
    xd, yd = xy_of(XYZ_d)
    dxy_d = abs(xd - xw) + abs(yd - yw)
    y_dev = abs((XYZ_d[1] / XYZ_white[1]) / d - 1.0)
    max_pwm_dxy = max(max_pwm_dxy, dxy_d)
    max_pwm_Y = max(max_pwm_Y, y_dev)
    print("| {:.2f} | {:.2e} | {:.2e} |".format(d, dxy_d, y_dev))
print()

# ---- 問い 3: ポンプ波長シフト (電流・温度の上昇で長波長側へ) ----
print("### 3. 電流・温度による青色ポンプ波長シフト (蛍光体は固定)")
print()
print("| ポンプのシフト dlambda [nm] | x | y | 基準との |dx|+|dy| | 色温度 (McCamy) [K] |")
print("|---|---|---|---|---|")
max_shift_dxy = 0.0
for dl in [0.0, 2.0, 5.0]:
    XYZ_s = xyz_of(ref_spd(r_white, P_CENTER_PUMP + dl), lam)
    xs, ys = xy_of(XYZ_s)
    dxy_s = abs(xs - xw) + abs(ys - yw)
    max_shift_dxy = max(max_shift_dxy, dxy_s)
    print("| {:+.0f} | {:.4f} | {:.4f} | {:.5f} | {:.0f} |".format(
        dl, xs, ys, dxy_s, cct_mccamy(xs, ys)))
print()

# ---- 問い 4: ストークス損失 ----
loss = 1.0 - 450.0 / 555.0
print("### 4. 蛍光体変換のストークス損失 (光子エネルギー比)")
print()
print("| 項目 | 値 |")
print("|---|---|")
print("| 励起波長 | 450 nm |")
print("| 蛍光波長 (蛍光体ピーク) | 555 nm |")
print("| 光子 1 個あたりのエネルギー損失 | {:.1%} |".format(loss))
print("| 残るエネルギー割合 | {:.1%} |".format(1.0 - loss))
print()

assert all(c > 0 for c in fit_asym[0]) and all(c > 0 for c in fit_sym[0]), "フィット重みは正であること"
assert fit_asym[1] < fit_sym[1], "非対称バンドの方が対称バンドより誤差が小さいこと"
assert fit_asym[1] < 0.05, "非対称バンド 1 成分の RMS 誤差は 5% 未満であること"
assert max_pwm_dxy < 1e-12, "PWM 調光は色度を変えないこと"
assert max_pwm_Y < 1e-12, "PWM 調光の輝度はデューティ比に比例すること"
assert max_shift_dxy > 1e-4, "ポンプ波長シフトは色度を変えること"
assert abs(loss - (1.0 - 450.0 / 555.0)) < 1e-15

print("assert: すべて通過")
print("結論:")
print("  1. 非対称バンド 1 成分は RMS {:.1%}・色度差 {:.4f}、対称バンドは RMS {:.1%}・色度差 {:.4f}。".format(
    fit_asym[1], dxy_asym, fit_sym[1], dxy_sym))
print("     赤側に伸びる裾 (非対称性) が効き、2 成分でも実用の誤差に収まる (分類 E 近似)。")
print("  2. PWM 調光は色度を変えない (分類 A 恒等、色度差 {:.1e})。".format(max_pwm_dxy))
print("  3. ポンプ波長シフト +5 nm で色度差 {:.4f} (分類 B/E、色度は変わる)。".format(max_shift_dxy))
print("  4. 450 -> 555 nm のストークス損失は {:.1%}。".format(loss))
