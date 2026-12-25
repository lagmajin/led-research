# ============================================================
# 33-led-beam-distribution: LED 配光曲線 — cosine-power ビームモデル
#
#   問い:
#   1. 前向き半球の cosine-power 光度 I(θ) = I0 cos^m θ の全光束は
#      Φ = 2π I0/(m+1) か。Gauss-Legendre の 2 次元角積分で独立に検証する (分類 A)。
#   2. FWHM の半値角は θ_h = arccos(2^{-1/m})、フルビームは 2θ_h か。
#      数値探索 (二分法) と一致し、m が大きいほど単調に狭くなるか (分類 A)。
#   3. 同じ Φ = 806 lm でも、全球等方電球 (4π) と前向き半球のランバート (m=1)・
#      狭配光 (m=4, 8) では軸上光度・中心照度・照らす池の半径がどう違うか (分類 B/E)。
#      m=1 の軸上光度が同光束の等方球平均の 4 倍 (20-direct-light-3d のアンカー) を
#      再現するか。
#
#   理想化・単位・定数:
#   - θ は光軸からの極角 [rad]。前向き半球 0 ≤ θ ≤ π/2 のみ放射し、裏側 (θ > π/2) は 0。
#   - I0 は軸上 (θ=0) の光度 [cd = lm/sr]、Φ は全光束 [lm]、E = I/d² は遠方場の
#     軸上照度 [lux = lm/m²] (受面は光軸に垂直)。d ≫ 光源の発光サイズでのみ成立 (B/E)。
#   - 全球等方モデル (製品クラス i) だけは 4π sr の全球に I = Φ/(4π) で一様放射する。
#     前向き半球モデル (ii, iii, 2π sr) とは放射域 (積分ドメイン) が違う。比較するのは
#     軸上光度と光束の集中度であって、全エネルギーではない (どちらも Φ = 806 lm を保存)。
#   - 実測の IES/配光データではなく、製品クラスの理想的な解析モデル。測定ビーム角や
#     実機の I(θ) 表の主張はしない (合成・理想化)。
#   - 乱数は使わない (決定論的な Gauss-Legendre 積分と二分法のみ)。
# ============================================================
import numpy as np

PHI = 806.0          # 定格全光束 [lm] (06/20/26 と同じ 60 W 相当 LED 電球)
D_ROOM = 2.0         # 遠方場の比較距離 [m]
M_TABLE = [1, 2, 4, 8, 16]   # 光束・FWHM を調べる cosine-power 次数
M_PRODUCT = [1, 4, 8]        # 製品クラス比較に出す次数


# ---------------- 解析モデル (仮説) ----------------

def I0_from_phi(phi, m):
    """軸上光度 I0 = Φ(m+1)/(2π) [cd] (前向き半球 cosine-power の規格化)。"""
    return phi * (m + 1.0) / (2.0 * np.pi)


def flux_closed(I0, m):
    """閉形式の全光束 Φ = 2π I0/(m+1) [lm]。

    ∫_hemisphere I0 cos^m θ dΩ
      = 2π I0 ∫_0^{π/2} cos^m θ sin θ dθ
      = 2π I0 /(m+1)   (u = cos θ の置換で ∫_0^1 u^m du = 1/(m+1))。
    """
    return 2.0 * np.pi * I0 / (m + 1.0)


def theta_half_formula(m):
    """FWHM 半値角 θ_h = arccos(2^{-1/m}) [rad]。cos^m θ_h = 1/2 の解析解。"""
    return np.arccos(2.0 ** (-1.0 / m))


def theta_half_search(m, iters=100):
    """cos^m θ = 1/2 を [0, π/2] の二分法で数値探索した θ_h [rad] (独立な数値解)。"""
    lo, hi = 0.0, 0.5 * np.pi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if np.cos(mid) ** m > 0.5:
            lo = mid      # まだ半値より明るい → 半値点は大きい角側
        else:
            hi = mid
    return 0.5 * (lo + hi)


def gl_hemisphere(n=96):
    """前向き半球 (θ∈[0,π/2], φ∈[0,2π]) の 2 次元 Gauss-Legendre 積分ノード。

    dΩ = sinθ dθ dφ。θ と φ の直積で、φ 積分も含めて数值的に行う
    (φ は被積分関数によらないが、あえて 2 次元で独立に積分する)。
    戻り値: TH [rad], PH [rad], W = sinθ wθ wφ (立体角の積分重み)。
    """
    tx, wx = np.polynomial.legendre.leggauss(n)   # θ 用 [-1,1]
    tp, wp = np.polynomial.legendre.leggauss(n)   # φ 用 [-1,1]
    theta = 0.25 * np.pi * (tx + 1.0)             # [-1,1] -> [0, π/2]
    wtheta = 0.25 * np.pi * wx
    phi = np.pi * (tp + 1.0)                      # [-1,1] -> [0, 2π]
    wphi = np.pi * wp
    TH = theta[:, None]
    PH = phi[None, :]                              # PH は φ 依存のない被積分でも形は保つ
    W = (wtheta[:, None] * wphi[None, :]) * np.sin(TH)
    return TH, PH, W


TH_GL, PH_GL, W_GL = gl_hemisphere(96)


def flux_numeric(I0, m):
    """Gauss-Legendre 2 次元角積分で Φ = ∫ I0 cos^m θ dΩ を数値計算 [lm]。"""
    integrand = I0 * (np.cos(TH_GL) ** m)         # φ 方向には一様 (軸対称)
    return float(np.sum(integrand * W_GL))


# ============================================================
# 1. 光束積分の検証 (m = 1,2,4,8,16)
# ============================================================
print("### 1. 光束積分: I(θ) = I0 cos^m θ の半球積分 Φ = 2π I0/(m+1)")
print()
print(f"定格光束 Φ = {PHI:.0f} lm。I0 = Φ(m+1)/(2π) で規格化し、Gauss-Legendre 96×96 "
      f"(θ∈[0,π/2], φ∈[0,2π], dΩ=sinθ dθ dφ) で独立に数値積分。")
print()
print("| m | I0 [cd] | Φ 閉形式 2πI0/(m+1) [lm] | Φ 数値積分 [lm] | 光束の相対誤差 | 規格化積分 ∫cos^m dΩ の相対誤差 |")
print("|---|---|---|---|---|---|")
flux_num = {}
norm_err = {}
for m in M_TABLE:
    I0 = I0_from_phi(PHI, m)
    phi_closed = flux_closed(I0, m)
    phi_num = flux_numeric(I0, m)
    flux_num[m] = phi_num
    norm_num = float(np.sum((np.cos(TH_GL) ** m) * W_GL))   # I0=1 の形の積分
    norm_exact = 2.0 * np.pi / (m + 1.0)
    err_f = abs(phi_num - phi_closed) / phi_closed
    err_n = abs(norm_num - norm_exact) / norm_exact
    norm_err[m] = err_n
    print(f"| {m} | {I0:.1f} | {phi_closed:.2f} | {phi_num:.2f} | {err_f:.2e} | {err_n:.2e} |")
print()
max_flux_err = max(abs(flux_num[m] - PHI) / PHI for m in M_TABLE)
max_norm_err = max(norm_err.values())
print(f"全 m で I0 規格化後の数値光束が Φ={PHI:.0f} lm を回復する最大相対誤差: {max_flux_err:.2e}。")
print(f"規格化積分 ∫_hemisphere cos^m θ dΩ = 2π/(m+1) との最大相対誤差: {max_norm_err:.2e}。")
print()

# ============================================================
# 2. FWHM ビーム角と単調性
# ============================================================
print("### 2. FWHM ビーム角: 半値角 θ_h = arccos(2^{-1/m}), フルビーム = 2θ_h")
print()
print("| m | θ_h 式 [度] | θ_h 数値探索 [度] | フルビーム 2θ_h [度] | 式-探索 差 [度] |")
print("|---|---|---|---|---|")
theta_h = {}
for m in M_TABLE:
    th_f = theta_half_formula(m)
    th_s = theta_half_search(m)
    theta_h[m] = th_f
    print(f"| {m} | {np.rad2deg(th_f):.2f} | {np.rad2deg(th_s):.2f} | "
          f"{np.rad2deg(2.0 * th_f):.2f} | {abs(np.rad2deg(th_f - th_s)):.2e} |")
print()
deg = {m: np.rad2deg(theta_h[m]) for m in M_TABLE}
print(f"m=1 は θ_h={deg[1]:.2f}° / フル {2*deg[1]:.2f}° (理想ランバート)、"
      f"m=2 は θ_h={deg[2]:.2f}° / フル {2*deg[2]:.2f}°。")
print(f"m=4 は フル {2*deg[4]:.2f}°、m=8 は フル {2*deg[8]:.2f}°、m=16 は フル {2*deg[16]:.2f}° "
      f"と、m が増えるほどビームは単調に狭くなる。")
print()

# ============================================================
# 3. 同じ Φ=806 lm の製品クラス比較 (遠方場 d=2 m)
# ============================================================
iso_I = PHI / (4.0 * np.pi)          # 全球等方点の光度 [cd]
iso_E = iso_I / D_ROOM ** 2          # その軸上照度 [lux]

print("### 3. 同じ Φ = 806 lm の製品クラス比較 (遠方場, 室間距離 d = {:.0f} m)".format(D_ROOM))
print()
print(f"(i) 全方向電球 (乳白グローブ + 口金の理想化) は全球等方点: I = Φ/(4π) = {iso_I:.1f} cd、"
      f"E(軸上, {D_ROOM:.0f} m) = {iso_E:.1f} lux。放射域は 4π sr。")
print("(ii)(iii) 前向き半球の cosine-power 放射器は放射域が 2π sr。同じ Φ を半球に濃縮し、")
print("     軸上光度 I0 = Φ(m+1)/(2π) と中心照度・プール半径が m で変わる。")
print()
print("| 製品クラス (理想化) | m | 放射域 | 軸上 I [cd] | 軸上 E=I/d² [lux] | フルビーム角 [度] | 半値池半径 d tanθ_h [m] | 等方球平均 Φ/(4π) に対する軸上比 |")
print("|---|---|---|---|---|---|---|---|")
print(f"| 全方向電球 (等方点) | — | 4π 全球 | {iso_I:.1f} | {iso_E:.1f} | — (等方, 半値なし) | — | 1.0 |")

product = {}
name_of = {
    1: "ランバート前向き (パネル/テープ/平面拡散窓)",
    4: "狭配光 (反射鏡/ダウンライト)",
    8: "狭配光スポット (レンズ/集光ビーム)",
}
for m in M_PRODUCT:
    I0 = I0_from_phi(PHI, m)
    th = theta_half_formula(m)
    E = I0 / D_ROOM ** 2
    r_pool = D_ROOM * np.tan(th)
    conc = I0 / iso_I                 # = 2(m+1): 同光束の等方球平均に対する軸上比
    product[m] = dict(I0=I0, th=th, E=E, r=r_pool, conc=conc)
    print(f"| {name_of[m]} | {m} | 2π 前向き半球 | {I0:.1f} | {E:.1f} | "
          f"{np.rad2deg(2.0 * th):.1f} | {r_pool:.2f} | {conc:.1f} |")
print()
p1, p4, p8 = product[1], product[4], product[8]
print(f"m=1 (ランバート) の I0/Φ = 1/π = {1/np.pi:.4f}、軸上比 I0/(Φ/4π) = {p1['conc']:.1f} "
      f"(20-direct-light-3d の遠方場アンカー E/E_iso = 4.00 と同じ)。")
print(f"同じ 806 lm でも m=4 で軸上 {p4['I0']:.0f} cd・{p4['E']:.0f} lux・池半径 {p4['r']:.2f} m、"
      f"m=8 で {p8['I0']:.0f} cd・{p8['E']:.0f} lux・池半径 {p8['r']:.2f} m。")
print("全球等方 (i) と前向き半球 (ii, iii) は Φ を積分する立体角域 (4π vs 2π) が違う。")
print("比較しているのは軸上の光度・集中度であり、全エネルギーではない (総光束はどれも 806 lm)。")
print("E = I/d² は d ≫ 光源サイズの遠方場のみ。近接場では面光源の積分 (20 の πL 飽和と")
print("点逆二乗則の過大評価) が要り、ここでは再計算しない (20 を参照)。")
print()

# ============================================================
# asserts — 解析恒等と独立な数値積分・数値探索・外部アンカー
# ============================================================

# (1) 光束保存と規格化 (分類 A 恒等を独立な GL 積分で検証)
for m in M_TABLE:
    I0 = I0_from_phi(PHI, m)
    assert abs(I0 / PHI - (m + 1.0) / (2.0 * np.pi)) < 1e-12, "I0 = Φ(m+1)/(2π)"
    assert abs(flux_closed(I0, m) - PHI) < 1e-9, "閉形式で Φ が保存される"
    assert abs(flux_num[m] - PHI) / PHI < 1e-3, "GL 数値積分が Φ を回復 (rtol 1e-3)"
    assert norm_err[m] < 1e-3, "規格化積分 ∫cos^m dΩ = 2π/(m+1)"
print("assert (1): 光束積分 Φ=2πI0/(m+1)・I0=Φ(m+1)/(2π)・GL 数値回復 すべて通過")

# (2) FWHM 解析解 vs 二分法探索・厳密アンカー・単調性
for m in M_TABLE:
    th_f = theta_half_formula(m)
    th_s = theta_half_search(m)
    assert abs(th_f - th_s) < 1e-10, f"FWHM 式と数値探索が一致 (m={m})"
    assert abs(np.cos(th_f) ** m - 0.5) < 1e-12, f"cos^m θ_h = 1/2 (m={m})"
assert abs(theta_half_formula(1) - np.pi / 3.0) < 1e-12, "m=1 の θ_h = 60°"
assert abs(2.0 * theta_half_formula(1) - 2.0 * np.pi / 3.0) < 1e-12, "m=1 のフルビーム = 120°"
assert abs(theta_half_formula(2) - np.pi / 4.0) < 1e-12, "m=2 の θ_h = 45°"
thetas = [theta_half_formula(m) for m in M_TABLE]
assert np.all(np.diff(thetas) < 0.0), "m が増えると θ_h は単調減少 (ビームが狭くなる)"
print("assert (2): FWHM 式 vs 数値探索・m=1 (120°)/m=2 (90°) アンカー・単調狭化 すべて通過")

# (3) 製品クラス: 64.1 cd 電球・4 倍アンカー・集中度・遠方 E=I/d²
assert abs(iso_I - PHI / (4.0 * np.pi)) < 1e-12, "等方点 I = Φ/(4π)"
assert 63.9 < iso_I < 64.3, f"電球の軸上光度は 20/26 の 64.1 cd アンカー ({iso_I:.2f} cd)"
I0_1 = I0_from_phi(PHI, 1)
assert abs(I0_1 / PHI - 1.0 / np.pi) < 1e-12, "m=1 の I0/Φ = 1/π"
assert abs(I0_1 / iso_I - 4.0) < 1e-12, "ランバート軸上は同光束等方球平均の 4 倍 (20 のアンカー)"
assert abs((I0_1 / D_ROOM ** 2) / (iso_I / D_ROOM ** 2) - 4.0) < 1e-12, "同距離で E_m1/E_iso = 4"
for m, expect_conc in [(1, 4.0), (4, 10.0), (8, 18.0)]:
    I0 = I0_from_phi(PHI, m)
    assert abs(I0 / iso_I - expect_conc) < 1e-9, f"m={m} の軸上集中度 = 2(m+1) = {expect_conc}"
    assert abs(flux_closed(I0, m) - PHI) < 1e-9, f"前向き半球 m={m} も Φ=806 lm を保存"
    # 遠方場の逆二乗則: 距離を 2 倍にすると E は 1/4 (式による関係、印刷値のハードコードでない)
    assert abs((I0 / (2 * D_ROOM) ** 2) / (I0 / D_ROOM ** 2) - 0.25) < 1e-12, "E ∝ 1/d²"
print("assert (3): 電球 64.1 cd・m=1 の 4 倍アンカー・集中度 2(m+1)・遠方 E=I/d² すべて通過")
print()
print("assert: すべて通過")
