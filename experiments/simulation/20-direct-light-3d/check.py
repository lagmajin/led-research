# ============================================================
# 20-direct-light-3d: 物理ベースの 3D 直接光シミュレータと検証
#
#   問い:
#   1. 任意の 3D 位置・向きに置いた光源 (円柱/矩形/点) と受面の間で、
#      ランバート面光源の直接照度
#        E(P,N) = ∫_A L cosθ_s cosθ_r / r² dA
#      を数値積分する汎用モデルは、04 の線光源の恒等 E = π L R / d と
#      Φ = π A L を再現するか (分類 A 恒等 / B 条件付き)。
#   2. 光源と受面を一緒に回転しても E は変わらないか (回転不変)。
#      受面法線が軸を向かない向きでも、受面の余弦則 E(β)=E(0)cosβ が
#      成り立つか (04 の「受面が軸に面しない向き」の残問、A/B)。
#   3. 矩形 (LED/OLED パネル) の遠方場は E = L A / d² = Φ/(π d²) で、
#      等方的点光源 Φ/(4πd²) とは軸上で 4 倍違う。近接場では E は πL に
#      飽和し、点光源の逆二乗則は破綻する (分類 B/E)。
#   4. 複数の現実的なランプ (T8 蛍光灯・LED パネル・電球) を 3D の部屋に
#      置き、床面照度・色 (表示用 RGB)・調光の線形性・重ね合わせを計算できるか
#      (分類 C/E、デモ)。
#
#   理想化:
#   - 光源は一様な放射輝度 L [cd/m²] のランバート面 (円柱は側面のみで端板なし、
#     矩形は片面発光)、または等方的点光源 I [cd]。
#   - 受面は遮蔽なし (光源と受面の間に障害物・相互反射なし)。大気の減衰なし。
#   - 数値積分は Gauss-Legendre。円柱は φ (全周) と z、矩形は u,v を積分し、
#     裏面は max(cos,0) で落とす。解析閉形式 (04) との差は積分誤差 (E)。
#   - 色は表示用の線形 RGB (照度 × ランプ色)。分光 → XYZ → RGB の厳密な色計算は
#     03/05/09 など既存実験に任せ、ここでは空間・光束・配光を主役にする。
# ============================================================
import numpy as np

_GL_CACHE = {}


def gl(n):
    if n not in _GL_CACHE:
        _GL_CACHE[n] = np.polynomial.legendre.leggauss(n)
    return _GL_CACHE[n]


def _norm(v, axis=-1):
    return np.linalg.norm(v, axis=axis, keepdims=True)


def basis(axis):
    """軸 a に垂直な正規直交基底 (a, u, v) を返す。"""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    tmp = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(a, tmp)
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    v /= np.linalg.norm(v)
    return a, u, v


# ---------------- 光源サンプラ: 面は (X, Ns, W) の Gauss 積分ノード ----------------

def cylinder(center, axis, length, radius, L, color=(1.0, 1.0, 1.0),
             n_phi=96, n_z=120):
    """円柱側面 (軸 axis、長さ length、半径 radius) を全周 φ と z でサンプル。"""
    a, u, v = basis(axis)
    tp, wp = gl(n_phi)
    tz, wz = gl(n_z)
    phi = np.pi * (tp + 1.0)          # [0, 2π]
    wphi = np.pi * wp
    z = 0.5 * length * tz             # [-length/2, length/2]
    wz = 0.5 * length * wz
    PHI, Z = np.meshgrid(phi, z, indexing='ij')
    WPHI, WZ = np.meshgrid(wphi, wz, indexing='ij')
    cp, sp = np.cos(PHI), np.sin(PHI)
    radial = cp[..., None] * u + sp[..., None] * v   # 外向き法線 (単位)
    X = np.asarray(center, dtype=float) + a * Z[..., None] + radius * radial
    W = radius * WPHI * WZ            # dA = R dφ dz の GL 重み
    return dict(kind='area', X=X.reshape(-1, 3), Ns=radial.reshape(-1, 3),
                W=W.reshape(-1), L=float(L), color=np.asarray(color, dtype=float))


def rect(center, normal, tangent, h1, h2, L, color=(1.0, 1.0, 1.0),
         n1=56, n2=56):
    """片面発光の矩形 (法線 normal、tangent 方向に半幅 h1/h2)。"""
    n = np.asarray(normal, dtype=float)
    n /= np.linalg.norm(n)
    t1 = np.asarray(tangent, dtype=float)
    t1 = t1 - n * np.dot(t1, n)       # normal に垂直化
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    t2 /= np.linalg.norm(t2)
    tu, wu = gl(n1)
    tv, wv = gl(n2)
    u, wu = h1 * tu, h1 * wu
    v, wv = h2 * tv, h2 * wv
    U, V = np.meshgrid(u, v, indexing='ij')
    WU, WV = np.meshgrid(wu, wv, indexing='ij')
    X = (np.asarray(center, dtype=float)
         + t1 * U[..., None] + t2 * V[..., None])
    Ns = np.broadcast_to(n, X.shape).copy()
    W = WU * WV                       # dA = du dv
    return dict(kind='area', X=X.reshape(-1, 3), Ns=Ns.reshape(-1, 3),
                W=(WU * WV).reshape(-1), L=float(L),
                color=np.asarray(color, dtype=float))


def point(pos, I, color=(1.0, 1.0, 1.0)):
    """等方的点光源 (光度 I [cd])。"""
    return dict(kind='point', X=np.asarray(pos, dtype=float)[None, :],
                I=float(I), color=np.asarray(color, dtype=float))


# ---------------- 汎用 3D 直接光積分 ----------------

def irradiance(emitters, P, N, chunk=32):
    """受面点 P (B,3) と法線 N (B,3) における照度 E [lux] と表示用 RGB を返す。

    E = Σ L max(cos_s,0) max(cos_r,0) / r² dA   (面光源)
      または I max(cos_r,0) / r²                (点光源)
    cos_s: 光源法線と 光源→受面 方向、cos_r: 受面法線と 受面→光源 方向。
    """
    P = np.atleast_2d(np.asarray(P, dtype=float))
    N = np.atleast_2d(np.asarray(N, dtype=float))
    N = N / _norm(N, axis=1)
    B = P.shape[0]
    E = np.zeros(B)
    Ergb = np.zeros((B, 3))
    for s in range(0, B, chunk):
        Pb, Nb = P[s:s + chunk], N[s:s + chunk]
        for em in emitters:
            col = em['color']
            if em['kind'] == 'area':
                X, Ns, W, L = em['X'], em['Ns'], em['W'], em['L']
                to_light = Pb[:, None, :] - X[None, :, :]      # 光源→受面
                r2 = (to_light * to_light).sum(-1)
                r = np.sqrt(r2)
                cos_s = (to_light * Ns[None, :, :]).sum(-1) / r
                cos_r = ((-to_light) * Nb[:, None, :]).sum(-1) / r
                geom = (L * W[None, :] * np.maximum(cos_s, 0.0)
                        * np.maximum(cos_r, 0.0) / r2)
                val = geom.sum(1)
            else:
                X, I = em['X'], em['I']
                to_light = Pb[:, None, :] - X[None, :, :]
                r2 = (to_light * to_light).sum(-1)
                r = np.sqrt(r2)
                cos_r = ((-to_light) * Nb[:, None, :]).sum(-1) / r
                val = (I * np.maximum(cos_r, 0.0) / r2).sum(1)
            E[s:s + chunk] += val
            Ergb[s:s + chunk] += val[:, None] * col[None, :]
    return E, Ergb


def rot_matrix(axis, ang_deg):
    """Rodrigues の回転行列。"""
    a = np.asarray(axis, dtype=float)
    a /= np.linalg.norm(a)
    th = np.deg2rad(ang_deg)
    x, y, z = a
    c, s, C = np.cos(th), np.sin(th), 1.0 - np.cos(th)
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def E_finite_exact(d, Z, R=1.0, L=1.0, n_phi=1024):
    """04 の有限長円柱の解析 z 積分 + φ 数値積分 (検証用の独立リファレンス)。

    受面は (d,0,0) で法線 -x (軸 z に面する)、円柱は原点中心・軸 z・長さ 2Z。
    """
    phi0 = np.arccos(R / d)
    t, w = gl(n_phi)
    phi = phi0 * t
    wphi = phi0 * w
    A = d * d + R * R - 2.0 * d * R * np.cos(phi)
    Iz = Z / (A * (A + Z * Z)) + np.arctan(Z / np.sqrt(A)) / A ** 1.5
    integrand = (d * np.cos(phi) - R) * (d - R * np.cos(phi)) * Iz
    return float(L * R * np.sum(wphi * integrand))


# ============================================================
# 1. 円柱 (ネオン/蛍光灯) の 3D 積分: 04 の線光源恒等・有限長・余弦則・回転不変
# ============================================================
print("### 1. 円柱面光源の 3D 積分と線光源モデル (R=1, L=1, d/R=2, 半長 Z=5)")
print()

R, Lc, d, Z = 1.0, 1.0, 2.0, 5.0
cyl = cylinder((0, 0, 0), (0, 0, 1), length=2 * Z, radius=R, L=Lc,
               n_phi=128, n_z=160)
P0 = np.array([[d, 0.0, 0.0]])
N0 = np.array([[-1.0, 0.0, 0.0]])
E_gen, _ = irradiance([cyl], P0, N0)
E_exact = E_finite_exact(d, Z, R, Lc)
E_line = np.pi * Lc * R / d

print("| 量 | 値 |")
print("|---|---|")
print(f"| 汎用 3D 積分 E_gen | {E_gen[0]:.6f} |")
print(f"| 有限長の解析積分 E_finite(d=2,Z=5) | {E_exact:.6f} |")
print(f"| 線光源モデル πLR/d (無限長) | {E_line:.6f} |")
print(f"| E_gen と E_finite の相対差 | {abs(E_gen[0]-E_exact)/E_exact:.2e} |")
print(f"| E_gen / (πLR/d) | {E_gen[0]/E_line:.5f} |")
print(f"| 有限長による端の誤差 (E_finite の E_line からの減り) | {1-E_exact/E_line:.3%} |")
print()

# 回転不変: 光源と受面を一緒に 37° 回す
Rm = rot_matrix((1, 1, 1), 37.0)
cyl_r = dict(cyl)
cyl_r['X'] = cyl['X'] @ Rm.T
cyl_r['Ns'] = cyl['Ns'] @ Rm.T
Pr = P0 @ Rm.T
Nr = N0 @ Rm.T
E_rot, _ = irradiance([cyl_r], Pr, Nr)
rot_rel = abs(E_rot[0] - E_gen[0]) / E_gen[0]
print(f"回転不変: 元の E={E_gen[0]:.8f}, 回転後 E={E_rot[0]:.8f}, 相対差 {rot_rel:.2e}")
print()

# 受面の余弦則: 法線を管軸 (z) のまわりに β 傾ける (in-plane tilt)
print("| 傾き β [度] | E(β) | E(0) cosβ | 相対差 |")
print("|---|---|---|---|")
E0 = E_gen[0]
cos_rows = []
for beta in (0.0, 15.0, 30.0, 45.0):
    b = np.deg2rad(beta)
    Nb = np.array([[-np.cos(b), -np.sin(b), 0.0]])
    Eb, _ = irradiance([cyl], P0, Nb)
    target = E0 * np.cos(b)
    rel = abs(Eb[0] - target) / target if beta > 0 else 0.0
    cos_rows.append((beta, Eb[0], target, rel))
    print(f"| {beta:.0f} | {Eb[0]:.6f} | {target:.6f} | {rel:.2e} |")
print()

assert abs(E_gen[0] - E_exact) / E_exact < 5e-3, "汎用 3D 積分は有限長の解析積分に一致"
assert 0.98 < E_gen[0] / E_line < 1.01, "Z/d=2.5 の有限管は線光源 πLR/d の 1% 以内"
assert E_exact < E_line, "有限長の端の欠けで無限長より小さい (04 の B 条件)"
assert rot_rel < 1e-9, "光源と受面を一緒に回しても照度は不変 (回転不変)"
for beta, Eb, target, rel in cos_rows[1:]:
    assert rel < 5e-3, f"受面の余弦則 E(β)=E(0)cosβ (β={beta:.0f}°)"
    assert Eb < E0, "法線を傾けると照度は減る"
print("assert (1): すべて通過")
print()

# ============================================================
# 2. 矩形パネル (LED/OLED): 遠方場・Φ=πAL・近接場の飽和と点光源近似の破綻
# ============================================================
print("### 2. 矩形パネル (600×600 mm, L=2860 cd/m²) の遠方場と近接場")
print()
Lp, hp = 2860.0, 0.3
Ap = (2 * hp) ** 2
Phi_p = np.pi * Ap * Lp

# 遠方 (d=10 m): 軸上で E ≈ L A / d² = Φ/(π d²)
d_far = 10.0
pan_far = rect((0, 0, d_far), (0, 0, -1), (1, 0, 0), hp, hp, Lp, n1=56, n2=56)
E_far, _ = irradiance([pan_far], np.array([[0, 0, 0.0]]), np.array([[0, 0, 1.0]]))
E_far = E_far[0]
E_LA = Lp * Ap / d_far ** 2
E_iso_far = Phi_p / (4 * np.pi * d_far ** 2)
Phi_rec = np.pi * d_far ** 2 * E_far

# 近接 (d=0.02 m): 無限面 πL に飽和し、等方点光源の逆二乗則は過大
d_near = 0.02
pan_near = rect((0, 0, d_near), (0, 0, -1), (1, 0, 0), hp, hp, Lp, n1=64, n2=64)
E_near, _ = irradiance([pan_near], np.array([[0, 0, 0.0]]), np.array([[0, 0, 1.0]]))
E_near = E_near[0]
E_iso_near = Phi_p / (4 * np.pi * d_near ** 2)

print(f"全光束 Φ = π A L = {Phi_p:.1f} lm (A={Ap:.2f} m²)")
print()
print("| 距離 d | 3D 積分 E [lux] | 面光源の式 | 等方点光源 Φ/(4πd²) | 比 E/E_iso |")
print("|---|---|---|---|---|")
print(f"| 遠方 {d_far:.0f} m | {E_far:.3f} | LA/d²={E_LA:.3f} | {E_iso_far:.3f} | {E_far/E_iso_far:.2f} |")
print(f"| 近接 {d_near:.2f} m | {E_near:.1f} | πL={np.pi*Lp:.1f} (無限面) | {E_iso_near:.0f} | {E_near/E_iso_near:.4f} |")
print()
print(f"遠方: 3D 積分と LA/d² の相対差 {abs(E_far-E_LA)/E_LA:.2e}、"
      f"Φ の逆算 πd²E = {Phi_rec:.1f} lm (Φ={Phi_p:.1f})。")
print(f"近接: E/(πL) = {E_near/(np.pi*Lp):.3f} で πL に飽和。"
      f"等方点光源は {E_iso_near/E_near:.0f} 倍過大 (逆二乗則の破綻)。")
print()

assert abs(E_far - E_LA) / E_LA < 0.02, "遠方場は E = LA/d²"
assert abs(E_far / E_iso_far - 4.0) < 0.08, "ランバート矩形の軸上強度は等方点の 4 倍"
assert abs(Phi_rec - Phi_p) / Phi_p < 0.02, "遠方照度から Φ=πAL を回復"
assert E_near < np.pi * Lp, "有限パネルの近接照度は無限面 πL 未満"
assert E_near / (np.pi * Lp) > 0.7, "d≪サイズでは πL に近い"
assert E_iso_near / E_near > 10.0, "近接場で等方点光源の逆二乗則は大きく外れる"
print("assert (2): すべて通過")
print()

# ============================================================
# 3. 3D の部屋デモ: T8 蛍光灯 + LED パネル + 電球 (点) の床面照度・色・調光
# ============================================================
print("### 3. 3D の部屋 (床 z=0) での複数ランプの照度と重ね合わせ")
print()

# 現実的な値 (06/10/11/15 の定格・輝度)
D8, L8, len8 = 0.026, 11254.0, 1.16          # T8 直管 3350 lm
A8 = np.pi * D8 * len8
Phi8 = np.pi * A8 * L8                        # = π² D ℓ L
panel = rect((1.6, 0.0, 2.4), (0, 0, -1), (1, 0, 0), 0.3, 0.3, 2860.0,
             color=(0.90, 0.95, 1.00), n1=40, n2=40)
tube = cylinder((0.0, 0.0, 2.5), (1, 0, 0), len8, D8 / 2, L8,
                color=(1.00, 0.97, 0.92), n_phi=48, n_z=72)
Phi_panel = np.pi * 0.36 * 2860.0
Phi_bulb = 806.0                              # 電球型 LED/白熱 806 lm 相当
I_bulb = Phi_bulb / (4 * np.pi)               # 等方点光源の光度 [cd]
bulb = point((-1.6, 0.0, 1.0), I_bulb, color=(1.00, 0.72, 0.45))
lamps = [tube, panel, bulb]

print("| ランプ | モデル | 寸法/高さ | 輝度 L または光度 I | 全光束 Φ [lm] |")
print("|---|---|---|---|---|")
print(f"| T8 蛍光灯 | 円柱側面 | D={D8*1e3:.0f} mm, ℓ={len8:.2f} m, z=2.5 m | {L8:.0f} cd/m² | {Phi8:.0f} |")
print(f"| LED パネル | 矩形片面 | 600×600 mm, z=2.4 m | 2860 cd/m² | {Phi_panel:.0f} |")
print(f"| 電球 | 等方点 (E) | z=1.0 m | {I_bulb:.1f} cd | {Phi_bulb:.0f} |")
print()

# 選択点での各光源の寄与
Ps = np.array([[0, 0, 0], [1.6, 0, 0], [-1.6, 0, 0], [0, 1.5, 0], [3, 3, 0]], dtype=float)
Ns = np.tile(np.array([[0.0, 0.0, 1.0]]), (5, 1))
labels = ["管の真下", "パネル真下", "電球真下", "脇 (y=1.5)", "隅 (3,3)"]
E_all5, rgb5 = irradiance(lamps, Ps, Ns)
E_t5, _ = irradiance([tube], Ps, Ns)
E_p5, _ = irradiance([panel], Ps, Ns)
E_b5, _ = irradiance([bulb], Ps, Ns)

print("| 床の点 | E 管 [lux] | E パネル [lux] | E 電球 [lux] | E 合計 [lux] | 表示 RGB |")
print("|---|---|---|---|---|---|")
for i, lab in enumerate(labels):
    r, g, b = rgb5[i] / max(rgb5[i].max(), 1e-9)
    print(f"| {lab} | {E_t5[i]:.1f} | {E_p5[i]:.1f} | {E_b5[i]:.1f} | {E_all5[i]:.1f} | "
          f"({r:.2f},{g:.2f},{b:.2f}) |")
print()

# 格子での重ね合わせ + 調光線形性 + ヒートマップ
g = np.linspace(-3, 3, 21)
GX, GY = np.meshgrid(g, g, indexing='xy')
G = np.stack([GX.ravel(), GY.ravel(), np.zeros(GX.size)], axis=1)
GN = np.tile(np.array([[0.0, 0.0, 1.0]]), (G.shape[0], 1))
E_grid, _ = irradiance(lamps, G, GN)
E_gt, _ = irradiance([tube], G, GN)
E_gp, _ = irradiance([panel], G, GN)
E_gb, _ = irradiance([bulb], G, GN)
E_sum = E_gt + E_gp + E_gb

tube_dim = cylinder((0, 0, 2.5), (1, 0, 0), len8, D8 / 2, L8 * 0.3,
                    color=(1.00, 0.97, 0.92), n_phi=48, n_z=72)
E_dim, _ = irradiance([tube_dim], G, GN)

# 点光源の 3D 逆二乗 + 余弦則: 電球は (bx,0,bz)。高さ h=bz、水平距離 ρ で
# 床の照度は E = I h/(ρ²+h²)^(3/2) (真下 ρ=0 なら E=I/h²)。
bx, bz = -1.6, 1.0
h_b, rho_b = bz, 1.0
P_ob = np.array([[bx + rho_b, 0, 0.0]])
E_ob, _ = irradiance([bulb], P_ob, np.array([[0, 0, 1.0]]))
E_ob_exact = I_bulb * h_b / (rho_b ** 2 + h_b ** 2) ** 1.5
E_under_b, _ = irradiance([bulb], np.array([[bx, 0, 0.0]]),
                          np.array([[0, 0, 1.0]]))
E_under_exact = I_bulb / h_b ** 2

print("床面照度ヒートマップ (sqrt スケール, 21×21, x,y ∈ [-3,3] m):")
grid2d = E_grid.reshape(21, 21)
chars = " .:-=+*#%@"
Emax = grid2d.max()
for row in grid2d:
    line = "".join(chars[min(int(np.sqrt(max(v, 0) / Emax) * (len(chars) - 1)), len(chars) - 1)]
                   for v in row)
    print("|" + line + "|")
print()
print(f"床面の最大照度 {E_grid.max():.0f} lux (LED パネル直下)、平均 {E_grid.mean():.0f} lux。"
      f"管・パネル・電球の各直下に明るい領域が重なり、電球 (806 lm, {I_bulb:.0f} cd) は"
      f"真下で {E_b5[2]:.0f} lux。")
print(f"重ね合わせ: 個別和 vs 全光源の最大差 {np.abs(E_sum-E_grid).max():.2e} lux。")
print(f"調光: 管を 30% にすると管寄与は {E_dim.max()/E_gt.max():.3f} 倍 "
      f"(線形、色度比は不変)。")
print(f"点光源の逆二乗+余弦: 斜め (ρ=h=1) で {E_ob[0]:.3f} vs I h/(ρ²+h²)^1.5 = "
      f"{E_ob_exact:.3f} lux、真下で {E_under_b[0]:.2f} vs {E_under_exact:.2f} lux。")
print()

assert np.allclose(E_grid, E_sum, rtol=1e-10, atol=1e-7), "照度は光源ごとに線形に重なる"
assert np.allclose(E_dim, 0.3 * E_gt, rtol=1e-9, atol=1e-8), "調光は輝度に比例 (PWM と同じく色度不変)"
assert abs(E_ob[0] - E_ob_exact) / E_ob_exact < 1e-8, "点光源の 3D 逆二乗 + 余弦則"
assert abs(E_under_b[0] - E_under_exact) / E_under_exact < 1e-8, "真下の点光源 E=I/h²"
assert 3200 < Phi8 < 3500, f"T8 の Φ=π²DℓL は定格 3350 lm 付近 ({Phi8:.0f})"
assert 3000 < Phi_panel < 3500, f"LED パネルの Φ=πAL は 3240 lm 付近 ({Phi_panel:.0f})"
assert abs(Phi_bulb - 4 * np.pi * I_bulb) < 1e-9, "等方点の全光束 Φ=4πI"
assert (rgb5 >= 0).all(), "表示 RGB は非負"
print("assert (3): すべて通過")
print()
print("assert: すべて通過")
