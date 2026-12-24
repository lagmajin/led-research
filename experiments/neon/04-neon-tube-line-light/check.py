import numpy as np

# ============================================================
# 04-neon-tube-line-light: ネオン管 (円柱面光源) と線光源モデル
#   問い 1: 無限長・ランバート円柱の照度は線光源モデル pi L R / d に一致するか
#           (分類 A 恒等: 数値的に 1e-14 で一致)
#   問い 2: 点光源近似の誤差はいくらか (分類 E/B 近似)
#   問い 3: 有限長 Z の管を無限長の線光源とみなす誤差はいくらか (分類 B 条件付き)
#   理想化: 円柱表面はランバート放射 (一定放射輝度 L)、受面は軸に面した平面
# ============================================================

R = 1.0   # 管半径
L = 1.0   # 放射輝度 (単位は任意)
N_QUAD = 1024
NODES, WEIGHTS = np.polynomial.legendre.leggauss(N_QUAD)
_E_INF_CACHE = {}


def _integration_nodes(d):
    # 見える面の範囲 phi in [-phi0, phi0], phi0 = arccos(R/d)
    phi0 = np.arccos(R / d)
    return phi0 * NODES, phi0 * WEIGHTS


def E_infinite(d):
    """無限長のランバート円柱 (半径 R, 放射輝度 L) から距離 d の照度
    E = L R (pi/2) int_{-phi0}^{phi0}
        (d cos - R)(d - R cos) / (d^2 + R^2 - 2 d R cos)^(3/2) dphi
    """
    if d in _E_INF_CACHE:
        return _E_INF_CACHE[d]
    phi, w = _integration_nodes(d)
    A = d * d + R * R - 2.0 * d * R * np.cos(phi)
    integrand = (d * np.cos(phi) - R) * (d - R * np.cos(phi)) / A**1.5
    val = float(L * R * (np.pi / 2.0) * np.sum(w * integrand))
    _E_INF_CACHE[d] = val
    return val


def E_finite(d, Z):
    """長さ 2Z (z = -Z..Z) の有限長円柱からの照度。
    z 積分は解析的に実行し、phi だけ数値積分する。
    """
    phi, w = _integration_nodes(d)
    A = d * d + R * R - 2.0 * d * R * np.cos(phi)
    Iz = Z / (A * (A + Z * Z)) + np.arctan(Z / np.sqrt(A)) / A**1.5
    integrand = (d * np.cos(phi) - R) * (d - R * np.cos(phi)) * Iz
    return float(L * R * np.sum(w * integrand))


def E_line(d):
    """線光源モデル: E = pi L R / d"""
    return np.pi * L * R / d


def E_point(d):
    """全放射束 (単位長あたり 2 pi^2 R L) を軸上の点光源とみなす近似"""
    return np.pi * L * R / (2.0 * d * d)


xs = [1.05, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0]
rows = []
for x in xs:
    e = E_infinite(x)
    el = E_line(x)
    ep = E_point(x)
    rows.append((x, e, el, abs(e - el) / e, ep, abs(e - ep) / e))

print("### 1. 無限長円柱の照度と近似 (R = 1, L = 1)")
print()
print("| d/R | 厳密解 E/(L R) | 線光源モデル pi L R/d /(L R) | 線モデルとの相対差 | 点光源近似 /(L R) | 点光源の相対誤差 |")
print("|---|---|---|---|---|---|")
for x, e, el, er, ep, epr in rows:
    print("| {:.2f} | {:.8f} | {:.8f} | {:.2e} | {:.5f} | {:.2%} |".format(
        x, e / (L * R), el / (L * R), er, ep / (L * R), epr))
print()

# 点光源近似の誤差 = 1 - R/(2d) の確認
max_point_formula_err = max(abs(r[5] - (1.0 - R / (2.0 * r[0]))) for r in rows)

# ---- 問い 3: 有限長の管 (長さ 2Z) を無限長の線光源とみなす誤差 ----
Zs = [2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0]
print("### 2. 有限長 Z (管の半長) の管を無限長の線光源とみなす相対誤差")
print()
print("| Z/R | d/R = 2 | d/R = 10 |")
print("|---|---|---|")
rows_f = []
for Z in Zs:
    e2 = abs(E_infinite(2.0) - E_finite(2.0, Z)) / E_infinite(2.0)
    e10 = abs(E_infinite(10.0) - E_finite(10.0, Z)) / E_infinite(10.0)
    rows_f.append((Z, e2, e10))
    print("| {:.0f} | {:.3%} | {:.3%} |".format(Z, e2, e10))
print()


def finite_err(Z_over_d, d_over_R):
    d = d_over_R
    Z = Z_over_d * d
    return abs(E_infinite(d) - E_finite(d, Z)) / E_infinite(d)


def threshold_z(target, d_over_R, lo=0.5, hi=200.0):
    # 誤差は Z/d に対して単調減少
    if finite_err(lo, d_over_R) < target:
        return lo
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if finite_err(mid, d_over_R) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


z5_d2 = threshold_z(0.05, 2.0)
z1_d2 = threshold_z(0.01, 2.0)
z5_d10 = threshold_z(0.05, 10.0)
z1_d10 = threshold_z(0.01, 10.0)

print("| 項目 | 値 |")
print("|---|---|")
print("| 相対誤差 <= 5% となる最小 Z/d (d/R = 2) | {:.2f} |".format(z5_d2))
print("| 相対誤差 <= 1% となる最小 Z/d (d/R = 2) | {:.2f} |".format(z1_d2))
print("| 相対誤差 <= 5% となる最小 Z/d (d/R = 10) | {:.2f} |".format(z5_d10))
print("| 相対誤差 <= 1% となる最小 Z/d (d/R = 10) | {:.2f} |".format(z1_d10))
print()

max_identity = max(r[3] for r in rows)
assert max_identity < 1e-10, "無限長円柱の照度は pi L R/d に一致すること (恒等)"
assert max_point_formula_err < 1e-12, "点光源近似の誤差は 1 - R/(2d) であること"
assert all(rows[i][5] < rows[i + 1][5] for i in range(len(rows) - 1)), "点光源の相対誤差 1 - R/(2d) は d/R とともに 1 へ近づくこと"
assert all(rows_f[i][1] > rows_f[i + 1][1] and rows_f[i][2] > rows_f[i + 1][2]
           for i in range(len(rows_f) - 1)), "有限長の誤差は Z とともに減ること"
assert finite_err(z5_d2, 2.0) > 0.049 and finite_err(z5_d2, 2.0) < 0.051
assert finite_err(z1_d10, 10.0) > 0.0099 and finite_err(z1_d10, 10.0) < 0.0101

print("assert: すべて通過")
print("結論:")
print("  1. 無限長・ランバート円柱の照度は、受面が軸に面するとき、")
print("     線光源モデル E = pi L R / d に厳密に等しい (分類 A 恒等, 最大相対差 {:.1e})。".format(max_identity))
print("     管の太さ R は線光源の強度 pi L R にまとまり、距離の依存は 1/d だけになる。")
print("  2. 点光源近似の相対誤差は 1 - R/(2d)。d/R = 10 でも {:.0%} で使いものにならない。".format(rows[6][5]))
print("  3. 有限長の管を無限長の線光源とみなすには (分類 B 条件付き):")
print("     d/R = 2 で Z/d >= {:.2f} (5% 以内), {:.2f} (1% 以内)".format(z5_d2, z1_d2))
print("     d/R = 10 で Z/d >= {:.2f} (5% 以内), {:.2f} (1% 以内)".format(z5_d10, z1_d10))
