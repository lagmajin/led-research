# -*- coding: utf-8 -*-
# ============================================================
# 31-ring-view-factor: 丸形蛍光灯 (円環トーラス) の形状係数・軸上照度・近接/遠方場
#
#   問い 1 (分類 A 恒等):
#     薄い円環線光源 (中心線半径 R_t, 管半径 r_t, 輝度 L) の中心軸上・高さ h の
#     照度は、線素カーネルを φ で一周積分すると
#         E_axis(h) = 4 π L r_t R_t h / (R_t^2 + h^2)^(3/2)
#     に閉じる。対称性で軸方向成分だけが残る。独立な Gauss-Legendre 積分と
#     有限トーラス面積積分 (r_t/R_t → 0 の収束) で検証する。
#
#   問い 2 (分類 A の物理 + E の収束):
#     遠方 d ≫ R_t で E d^2 → I_axis。ランバート・トーラスは等方的点ではなく、
#     軸上の見かけの投影面積は円環 A_proj = π[(R+r)^2-(R-r)^2] = 4π R r、
#     I_axis = L A_proj = 4π R r L。全光束 Φ = 4π^3 R r L、等方平均 Φ/(4π) に
#     対する異方性係数は I_axis/(Φ/4π) = 4/π ≈ 1.273 (軸上で約 27% 明るい)。
#     ※ 指示文には「4/π^2 ≈ 1.273」とあったが、4/π^2 = 0.4053 で 1.273 にならない。
#       代数と数値積分が支持する正しい係数は 4/π (≈1.2732)。失敗の記録は note.md。
#
#   問い 3 (分類 B 条件付き + E 近似):
#     受光点が管に近い (管までの距離 d_perp ≪ R_t) と局所的に直管に見え、
#     04 の無限直管則 E = π L r_t / d (受面が管軸に面する) が使える。
#     横ずれ u = ρ - R_t があり受面が水平なままなら、受面余弦 cosβ = h/d_perp を
#     掛けた E = π L r_t h/(u^2+h^2) が正しい (04 の直管則 + 20 の余弦則)。
#     遠方では軸上の点/軸形式 E ≈ I_axis/h^2 に移る。各近似が 5% 以内になる
#     幾何条件を h/R_t, d_perp/R_t の表で定量化する。
#
#   理想化・単位:
#     - 管側面は一様輝度 L [cd/m^2] のランバート拡散。ガラスの屈折・口金の暗部なし。
#     - 薄い円環 r_t ≪ R_t。自己遮蔽は軸上では投影円環に対応 (裏面は cos_s で除去)。
#       反射笠・ハウジング・相互反射・大気減衰なし。受面は円環面に平行な水平面で、
#       円環側 (下向き法線) を向く。照度 E [lx = lm/m^2]、光度 I [cd]、光束 Φ [lm]。
#     - 数値積分は決定論的 Gauss-Legendre (乱数なし)。線素カーネルは 04/18/20 から
#       流用した単体動作のコピー (他実験ディレクトリから import しない)。
# ============================================================
import numpy as np

_GL_CACHE = {}


def gl(n):
    """Gauss-Legendre ノード・重み [-1,1] (キャッシュ付き)。"""
    if n not in _GL_CACHE:
        _GL_CACHE[n] = np.polynomial.legendre.leggauss(n)
    return _GL_CACHE[n]


# ============================================================
# 寸法: 10-fluorescent-forms の丸形 30 形 (FCL30EX-D 28 W, 2050 lm)
#   平均径 196 mm → R_t = 0.098 m, 管径 29 mm → r_t = 0.0145 m, L = 11632 cd/m^2
# ============================================================
R_T = 0.098
R_TUBE = 0.0145
LUM = 11632.0
EPS = R_TUBE / R_T

PHI_PER_LEN = 2.0 * np.pi**2 * R_TUBE * LUM          # φ_ℓ = 2π² r L [lm/m]
A_TORUS = 4.0 * np.pi**2 * R_T * R_TUBE              # Pappus 面積 4π² R r [m²]
PHI_TOT = np.pi * A_TORUS * LUM                      # Φ = π A L = 4π³ R r L [lm]
I_AXIS = 4.0 * np.pi * R_T * R_TUBE * LUM            # I_axis = L A_proj = 4π R r L [cd]
I_MEAN = PHI_TOT / (4.0 * np.pi)                     # 等方球の平均光度 Φ/(4π) [cd]
ANISO = I_AXIS / I_MEAN                              # = 4/π


# ============================================================
# 線素カーネル (薄い直管円柱の φ 積分済み):
#   dE = (2 L r / s²) q cosθ_r ds,  q = sqrt(1-(ω・a)²)
#   a: 管軸方向, ω: 線素→受光点, q: 断面の見える弧の積分 2q の q 部分
#   (φ_ℓ = 2π² r L を使えば 2Lr = φ_ℓ/π²)。無限直管で E = π L r / d (04)。
# 円環: Q(φ)=(R cosφ,R sinφ,0), a=(-sinφ,cosφ,0), ds=R dφ,
#   受光点 P=(ρ,0,h), 受面法線 N=(0,0,-1) (下向き), cosθ_r = h/s。
# ============================================================
def ring_E_gl(rho, h, R=R_T, r=R_TUBE, L=LUM, n=1024):
    """円環線光源から P=(ρ,0,h) の水平面 (法線 -z) への照度を GL 積分。"""
    t, w = gl(n)
    phi = np.pi * (t + 1.0)          # [0, 2π]
    wphi = np.pi * w
    cp, sp = np.cos(phi), np.sin(phi)

    dx = rho - R * cp
    dy = -R * sp
    dz = np.full_like(phi, h)
    s2 = dx * dx + dy * dy + dz * dz
    s = np.sqrt(s2)

    # ω・a, a=(-sinφ, cosφ, 0)。円環では -ρ sinφ / s になる (R の項は消える)。
    om_dot_a = (dx * (-sp) + dy * cp) / s
    q2 = np.clip(1.0 - om_dot_a**2, 0.0, 1.0)
    q = np.sqrt(q2)
    cos_r = h / s                    # (-N)・ω, N=(0,0,-1), h>0 で正

    dE_dphi = (2.0 * L * r / s2) * q * cos_r * R   # ds/dφ = R
    return float(np.sum(wphi * dE_dphi))


def ring_E_axis_closed(h, R=R_T, r=R_TUBE, L=LUM):
    """問い1 の閉形式: E_axis(h) = 4π L r R h / (R²+h²)^(3/2)。"""
    return 4.0 * np.pi * L * r * R * h / (R * R + h * h) ** 1.5


def torus_E(rho, h, R=R_T, r=R_TUBE, L=LUM, n_phi=200, n_psi=80):
    """独立検証: 有限トーラス全面積の 2D GL 積分。受光点 P=(ρ,0,h), 法線 N=(0,0,-1)。
    X=((R+r cosψ)cosφ,(R+r cosψ)sinφ,r sinψ), n=(cosψ cosφ,cosψ sinφ,sinψ),
    dA = r(R+r cosψ) dφ dψ。裏面は max(cos_s,0) で除去。
    ρ=0 の軸上と ρ≈R の管真上・近傍では、外部の受光点から自己遮蔽がないことを
    別途確認済み (近接する管への視線の最近距離が r より大きい)。
    """
    tp, wp = gl(n_phi)
    tq, wq = gl(n_psi)
    phi = np.pi * (tp + 1.0)
    psi = np.pi * (tq + 1.0)
    wphi = np.pi * wp
    wpsi = np.pi * wq
    PHI, PSI = np.meshgrid(phi, psi, indexing='ij')
    WPHI, WPSI = np.meshgrid(wphi, wpsi, indexing='ij')

    cp, sp = np.cos(PHI), np.sin(PHI)
    cpsi, spsi = np.cos(PSI), np.sin(PSI)
    rad = R + r * cpsi
    Xx, Xy, Xz = rad * cp, rad * sp, r * spsi
    Nx, Ny, Nz = cpsi * cp, cpsi * sp, spsi

    dx, dy, dz = rho - Xx, -Xy, h - Xz       # P=(ρ,0,h) - X
    s2 = dx * dx + dy * dy + dz * dz
    s = np.sqrt(s2)
    cos_s = np.maximum((dx * Nx + dy * Ny + dz * Nz) / s, 0.0)
    cos_r = np.maximum(dz / s, 0.0)          # N=(0,0,-1) → (-N)・ω = dz/s
    dA = r * rad
    E = L * np.sum(WPHI * WPSI * cos_s * cos_r / s2 * dA)
    return float(E)


def projected_area_axis(R=R_T, r=R_TUBE, n=200):
    """軸上 (+z) から見た可視投影面積 A_proj。可視上半 ψ∈(0,π) では sinψ>0 で
    max のキンクがないので、その区間を直接 GL 積分する (φ 積分は 2π)。
    A_proj = 2π r ∫_0^π sinψ (R+r cosψ) dψ = 4π R r。"""
    t, w = gl(n)
    psi = 0.5 * np.pi * (t + 1.0)     # [0, π]
    wpsi = 0.5 * np.pi * w
    integrand = np.sin(psi) * r * (R + r * np.cos(psi))
    return float(2.0 * np.pi * np.sum(wpsi * integrand))


def straight_E_face(h, r=R_TUBE, L=LUM):
    """04 の無限直管則 (受面が管軸に面する): E = π L r / h。ρ=R で真上のとき。"""
    return np.pi * L * r / h


def straight_E_horizontal(u, h, r=R_TUBE, L=LUM):
    """水平な受面・横ずれ u=ρ-R 込みの無限直管: E = π L r h/(u²+h²)。
    d_perp=sqrt(u²+h²), 受面余弦 cosβ=h/d_perp を 04 の facing 則に掛けたもの。"""
    return np.pi * L * r * h / (u * u + h * h)


# ============================================================
# 0. 寸法と全光束
# ============================================================
print("### 0. 丸形 30 形の寸法と光束 (10-fluorescent-forms の入力)")
print()
print("| 量 | 値 |")
print("|---|---|")
print(f"| 中心線半径 R_t [m] | {R_T:.4f} (平均径 196 mm) |")
print(f"| 管半径 r_t [m] | {R_TUBE:.4f} (管径 29 mm, 指示の ~0.015) |")
print(f"| 輝度 L [cd/m²] | {LUM:.0f} |")
print(f"| 細さの比 r_t/R_t | {EPS:.3f} |")
print(f"| 単位長あたり光束 φ_ℓ=2π² r_t L [lm/m] | {PHI_PER_LEN:.1f} |")
print(f"| トーラス面積 A=4π² R_t r_t [m²] | {A_TORUS:.5f} |")
print(f"| 全光束 Φ=πAL=4π³ R_t r_t L [lm] | {PHI_TOT:.0f} |")
print(f"| 軸上光度 I_axis=4π R_t r_t L [cd] | {I_AXIS:.1f} |")
print(f"| 等方平均光度 Φ/(4π) [cd] | {I_MEAN:.1f} |")
print(f"| 異方性係数 I_axis/(Φ/4π) = 4/π | {ANISO:.4f} |")
print()
assert 2000.0 < PHI_TOT < 2100.0, f"Φ は 10 の定格 2050 lm 付近 ({PHI_TOT:.0f})"
assert abs(ANISO - 4.0 / np.pi) < 1e-12

# ============================================================
# 1. 軸上照度の閉形式 vs 独立 GL 積分 (問い1, A)
# ============================================================
print("### 1. 軸上照度 E_axis(h): 閉形式 4πLrRh/(R²+h²)^(3/2) と GL 積分")
print()
print("| h/R_t | h [m] | 閉形式 E [lx] | GL 積分 E [lx] | 相対差 |")
print("|---|---|---|---|---|")
axis_H = [0.3, 0.5, 1.0, 2.0, 5.0]
max_rel_axis = 0.0
for H in axis_H:
    h = H * R_T
    e_closed = ring_E_axis_closed(h)
    e_gl = ring_E_gl(0.0, h, n=1024)
    rel = abs(e_gl - e_closed) / e_closed
    max_rel_axis = max(max_rel_axis, rel)
    print(f"| {H:.2f} | {h:.4f} | {e_closed:.4f} | {e_gl:.4f} | {rel:.2e} |")
print()
print(f"閉形式と GL 積分の最大相対差 {max_rel_axis:.2e} (薄い円環理想化で分類 A 恒等)。")
print()
assert max_rel_axis < 1e-6, "軸上閉形式は独立な GL 線素積分に一致すること"

# 独立検証: 有限トーラス面積積分が r/R → 0 で閉形式に収束するか
print("独立検証: 有限トーラス全面積 2D GL 積分の閉形式 (r→0) からの比")
print()
print("| r_t/R_t | h/R_t | E_torus/E_closed |")
print("|---|---|---|")
conv_rows = []
for eps_v, H in [(EPS, 0.5), (EPS, 1.0), (EPS, 2.0), (EPS / 2, 1.0), (EPS / 4, 1.0)]:
    r_v = eps_v * R_T
    h = H * R_T
    e_t = torus_E(0.0, h, r=r_v)
    e_c = ring_E_axis_closed(h, r=r_v)
    ratio = e_t / e_c
    conv_rows.append((eps_v, H, ratio))
    print(f"| {eps_v:.4f} | {H:.1f} | {ratio:.5f} |")
print()
r_real_h1 = [r[2] for r in conv_rows if abs(r[0] - EPS) < 1e-9 and r[1] == 1.0][0]
r_half = [r[2] for r in conv_rows if abs(r[0] - EPS / 2) < 1e-12][0]
r_quarter = [r[2] for r in conv_rows if abs(r[0] - EPS / 4) < 1e-12][0]
print(f"現実の r/R={EPS:.3f} でも閉形式 (薄い線環) との差は H=1 で {abs(r_real_h1-1):.2%} 程度。")
print(f"r/R を半分・4分の1にすると比は {r_half:.5f}, {r_quarter:.5f} と 1 に収束する。")
print()
assert abs(r_quarter - 1.0) < 1e-2, "r/R→0 でトーラス面積積分は線環閉形式に収束"
assert abs(r_quarter - 1.0) < abs(r_half - 1.0) < abs(r_real_h1 - 1.0) or \
       abs(r_quarter - 1.0) <= abs(r_half - 1.0), "r を細くするほど閉形式に近づく"

# ============================================================
# 2. 遠方場・点光源極限と異方性 (問い2)
# ============================================================
print("### 2. 遠方場: E·h² → I_axis = 4πRrL、等方平均との異方性")
print()
A_proj_num = projected_area_axis()
print(f"軸上投影面積 A_proj (数値積分) = {A_proj_num:.6e} m²、"
      f"4πR_t r_t = {4*np.pi*R_T*R_TUBE:.6e} m²、"
      f"相対差 {abs(A_proj_num-4*np.pi*R_T*R_TUBE)/(4*np.pi*R_T*R_TUBE):.2e}。")
print()
assert abs(A_proj_num - 4 * np.pi * R_T * R_TUBE) / (4 * np.pi * R_T * R_TUBE) < 1e-6

print("| h/R_t | h [m] | E (GL) [lx] | E·h²/I_axis | 遠方形式 I_axis/h² との相対誤差 |")
print("|---|---|---|---|---|")
far_H = [3.0, 5.0, 8.0, 12.0, 20.0, 50.0, 100.0]
far_ratios = []
for H in far_H:
    h = H * R_T
    e = ring_E_gl(0.0, h, n=512)
    eh2_over_I = e * h * h / I_AXIS
    e_far = I_AXIS / (h * h)
    err_far = abs(e - e_far) / e_far
    far_ratios.append(eh2_over_I)
    print(f"| {H:.1f} | {h:.3f} | {e:.4f} | {eh2_over_I:.5f} | {err_far:.3%} |")
print()
print(f"大距離で E·h²/I_axis → {far_ratios[-1]:.5f} (1 に収束)。"
      f"E·h²/(Φ/4π) = {far_ratios[-1]*ANISO:.4f} → 4/π = {4/np.pi:.4f}。")
print(f"異方性係数 I_axis/(Φ/4π) = {ANISO:.4f} = 4/π (軸上は等方平均より約 "
      f"{(ANISO-1):.1%} 明るい)。")
print(f"[指示文の typo] 4/π² = {4/np.pi**2:.4f} は 1.273 にならない。"
      f"データが支持するのは 4/π = {4/np.pi:.4f} で、1.273 と「27% 明るい」は正しい。")
print()
assert far_ratios[-1] > 0.999 and far_ratios[-1] < 1.0 + 1e-3, "h/R=100 で E h²→I_axis"
assert all(far_ratios[i] < far_ratios[i + 1] for i in range(len(far_ratios) - 1)), \
    "E h²/I_axis は 1 へ単調増加 (有限環の補正 (1+(R/h)²)^(-3/2))"
assert abs(far_ratios[-1] * ANISO - 4.0 / np.pi) < 1e-2, "遠方積分から異方性 4/π を回復"
assert abs(I_AXIS / I_MEAN - 4.0 / np.pi) < 1e-12

# 遠方 5% 閾値 (軸上): (1+(R/h)^2)^(-3/2) >= 0.95
def far_err(H):
    return 1.0 - (1.0 + 1.0 / H**2) ** (-1.5)

lo, hi = 1.0, 100.0
for _ in range(80):
    mid = 0.5 * (lo + hi)
    if far_err(mid) > 0.05:
        lo = mid
    else:
        hi = mid
H_far5 = 0.5 * (lo + hi)
print(f"軸上で遠方点/軸形式 I_axis/h² が 5% 以内になるのは h/R_t ≳ {H_far5:.2f} "
      f"(解析条件 (1+(R/h)²)^(-3/2) ≥ 0.95)。")
print()

# ============================================================
# 3. 近接場: 直管法則 E=πLr/d (問い3a, B 条件付き + E)
#    受光点を管の真上 ρ=R_t, 高さ h。d_perp=h で受面は管軸に面する。
# ============================================================
print("### 3. 管真上 (ρ=R_t) の近接場: 円環 GL vs 無限直管則 πLr/h")
print()
print("| h/R_t | h [mm] | E_ring (GL) [lx] | E_straight=πLr/h [lx] | E_ring/E_straight | 直管則の相対誤差 |")
print("|---|---|---|---|---|---|")
near_H = [0.15, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0, 5.0]
near_rows = []
for H in near_H:
    h = H * R_T
    e_r = ring_E_gl(R_T, h, n=2048)
    e_s = straight_E_face(h)
    ratio = e_r / e_s
    err = abs(e_r - e_s) / e_s
    near_rows.append((H, h, e_r, e_s, ratio, err))
    print(f"| {H:.2f} | {h*1e3:.1f} | {e_r:.1f} | {e_s:.1f} | {ratio:.4f} | {err:.2%} |")
print()

# GL 収束確認 (最も鋭いピーク H=0.15)
e_1024 = ring_E_gl(R_T, 0.15 * R_T, n=1024)
e_2048 = ring_E_gl(R_T, 0.15 * R_T, n=2048)
print(f"GL 収束確認 (H=0.15): n=1024 vs 2048 の相対差 {abs(e_1024-e_2048)/e_2048:.2e}。")
print()
assert abs(e_1024 - e_2048) / e_2048 < 1e-3, "近接場の鋭いピークも GL で収束"

# 直管則の「最初の 5% 超え」閾値 (小 H 側)。誤差は H=0.15→0.30 で単調に増える。
def straight_err(H):
    h = H * R_T
    return abs(ring_E_gl(R_T, h, n=1024) / straight_E_face(h) - 1.0)

H_near5 = float('nan')
for i in range(len(near_H) - 1):
    H1, H2 = near_H[i], near_H[i + 1]
    if straight_err(H1) < 0.05 <= straight_err(H2):
        lo, hi = H1, H2
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if straight_err(mid) < 0.05:
                lo = mid
            else:
                hi = mid
        H_near5 = 0.5 * (lo + hi)
        break

print(f"管真上 (ρ=R_t) で直管則 πLr/h が 5% 以内なのは、局所近接場 h/R_t ≲ {H_near5:.2f}。")
print("それより離れると環は直管より明るくなる (ループが回り込み、遠側の管が broadside に")
print("見える)。H≈3 で比が偶然 1 に戻るが、これは直管の 1/h 則と遠方の 1/h² 則の遷移域での")
print(f"相殺であって直管則への再接近ではなく、H=5 では直管則は {near_rows[-1][5]:.0%} 過大になる。")
print()

# 独立検証: オフアクシス (ρ≈R) の線素 GL を有限トーラス全面積積分と突き合わせる
print("独立検証: 管真上・近傍の線素 GL vs 有限トーラス 2D 面積積分 (r_t/R_t=0.148)")
print()
print("| ρ/R_t | h/R_t | E_line (GL) [lx] | E_torus (面積積分) [lx] | 相対差 |")
print("|---|---|---|---|---|")
check_pts = [(1.0, 0.2), (1.0, 1.2), (1.0, 3.0), (0.9, 0.2)]
torus_check = []
for rhoR, H in check_pts:
    h = H * R_T
    rho = rhoR * R_T
    e_line = ring_E_gl(rho, h, n=1024)
    e_tor = torus_E(rho, h, n_phi=300, n_psi=160)
    rel = abs(e_line - e_tor) / e_tor
    torus_check.append((rhoR, H, e_line, e_tor, rel))
    print(f"| {rhoR:.1f} | {H:.1f} | {e_line:.1f} | {e_tor:.1f} | {rel:.2%} |")
print()
assert all(c[4] < 0.10 for c in torus_check), "オフアクシスでも線素 GL と独立トーラス積分が概ね一致"

# 近接極限と破綻の assert
assert near_rows[0][4] > 0.90, "管に近い H=0.15 では直管則に概ね近い (局所直管化)"
assert near_rows[2][5] > 0.05, "H=0.30 では直管則が 5% を超えて外れ始める"
assert near_rows[-1][4] < near_rows[0][4], "H が大きくなると直管則から外れる"
assert near_rows[-1][5] > 0.05, "H=5 では直管則は 5% を超えて外れる (遠方で 1/h→1/h² の破綻)"

# ============================================================
# 4. 横ずれと受面余弦: 水平受面での直管則 (問い3a の条件 B)
#    h/R=0.2 (h=19.6 mm > r_t=14.5 mm で管外), ρ=R+u。
# ============================================================
print("### 4. 横ずれ u=ρ-R_t と受面余弦 (h/R_t=0.2, 水平受面)")
print()
print("| u/R_t | d_perp/R_t | E_ring (GL) [lx] | E=πLr h/(u²+h²) [lx] | 相対差 |  naive πLr/d_perp [lx] | naive/ring |")
print("|---|---|---|---|---|---|---|")
h_fix = 0.2 * R_T
# u>=0: 環の外側への横ずれ (局所直管+余弦が素直に効く)。u=-0.1: 内側 (環のループ内)。
u_list = [0.0, 0.1, 0.2, -0.1]
off_rows = []
for uR in u_list:
    u = uR * R_T
    rho = R_T + u
    d_perp = np.sqrt(u * u + h_fix * h_fix)
    e_ring = ring_E_gl(rho, h_fix, n=1024)
    e_cos = straight_E_horizontal(u, h_fix)
    e_naive = straight_E_face(d_perp)     # 04 の facing 則を水平面上でそのまま使う誤用
    rel = abs(e_ring - e_cos) / e_cos
    naive_over = e_naive / e_ring
    off_rows.append((uR, d_perp / R_T, e_ring, e_cos, rel, e_naive, naive_over, d_perp / h_fix))
    print(f"| {uR:+.2f} | {d_perp/R_T:.3f} | {e_ring:.1f} | {e_cos:.1f} | {rel:.2%} | "
          f"{e_naive:.1f} | {naive_over:.3f} |")
print()
print("u=0 (真上) では水平受面が管軸を向き 04 の πLr/h と一致。外側への横ずれ u>0 では、")
print("水平受面に余弦 cosβ=h/d_perp が必要で、補正後 E=πLr h/(u²+h²) が環 GL に近い。")
print("補正なしの πLr/d_perp は d_perp/h=sqrt(1+(u/h)²) だけ過大 (受面が管を向いていない)。")
print("内側 u=-0.1 (受光点が環のループ内 ρ<R) では、閉じた環が全周から回り込み、")
print("局所直管+余弦モデルより環 GL が明るい (+14% 程度)。直管則は「1 本の直管」の近似で、")
print("ループの閉塞 (内側での回り込み) までは扱えない B 条件の破れ。")
print()

by_u = {r[0]: r for r in off_rows}
# 余弦補正の係数は解析的に厳密: e_naive/e_cos = d_perp/h = sqrt(1+(u/h)^2)
for r in off_rows:
    assert np.isclose(r[5] / r[3], r[7], rtol=1e-12), "naive/補正後 = d_perp/h (受面余弦)"
# 外側・小 d_perp/R では余弦補正直管則が環に概ね一致 (B 条件, d_perp/R≲0.22)
for uR in (0.0, 0.1):
    r = by_u[uR]
    assert r[4] < 0.08, f"外側・局所 (u/R={uR}) では余弦補正直管則が環に近い"
assert abs(by_u[0.0][2] - by_u[0.0][3]) / by_u[0.0][3] < 0.05, "真上 u=0 で直管則と 5% 以内"
# 外側の横ずれでは補正なし naive が過大 (受面が管を向いていない)
for uR in (0.1, 0.2):
    assert by_u[uR][6] > 1.05, f"外側 u/R={uR} では補正なし πLr/d_perp が過大"
# 内側ループ: 回り込みで環が局所直管+余弦より明るく、同じ |u| の外側より非対称にずれる
rin, rout = by_u[-0.1], by_u[0.1]
assert rin[2] > rin[3] * 1.08, "内側ループでは環の回り込みで局所直管モデルより明るい"
assert rin[4] > rout[4] * 2.0, "内側 (-u) は外側 (+u) より直管近似の誤差が大きい (ループ閉塞)"

print("結論:")
print(f"  1. 薄い円環の軸上照度は E=4πLrRh/(R²+h²)^(3/2) に閉じ、GL と最大相対差 "
      f"{max_rel_axis:.1e}、有限トーラスも r/R→0 で収束 (分類 A)。")
print(f"  2. 遠方で E h²→I_axis=4πRrL、異方性 I_axis/(Φ/4π)=4/π={4/np.pi:.4f} "
      f"(等方平均より約 27% 明るい)。指示の 4/π² は typo で正しくは 4/π。")
print(f"  3. 直管則 πLr/d は管真上の局所近接場 h/R≲{H_near5:.2f} で 5% 以内 (B 条件+E)。"
      f"離れると環はループの回り込みで直管より明るくなり、遠方は 1/h² の軸形式 "
      f"I_axis/h² に移る (軸上の 5% 目安 h/R≳{H_far5:.1f})。横ずれでは受面余弦 "
      f"h/d_perp の補正が要り、補正なしは sqrt(1+(u/h)²) 過大。内側ループ (ρ<R) では "
      f"回り込みで直管+余弦モデルより明るくなり、1 本直管の B 条件が破れる。")
print()
print("assert (1): 問い1 軸上閉形式・GL/トーラス検証 — すべて通過")
print("assert (2): 問い2 遠方収束・投影円環・異方性 4/π — すべて通過")
print("assert (3): 問い3 近接直管則・5%閾値・横ずれ余弦・ループ閉塞 — すべて通過")
print()
print("assert: すべて通過")
