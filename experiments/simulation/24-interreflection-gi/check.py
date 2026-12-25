# ============================================================
# 24-interreflection-gi: 拡散相互反射 (1 バウンス GI) と影の持ち上げ・色滲み
#
#   問い:
#   1. 拡散反射面 (反射率 ρ) に直接照度 E_d が当たると、その面は放射輝度
#      L_b = ρ E_d / π の 2 次光源になる。バウンス照度は E_b = ρ E_d F
#      (F は受面からバウンス面への視野率) か。同軸平行円盤の微分視野率は
#      F = R²/(R²+h²) (無限床/天井で F→1) の解析解と数値積分が一致するか (分類 A)。
#   2. 色付き反射面 (ρ_rgb) のバウンスは受面をその色に染めるか (カラーブリード)。
#   3. 21 の黒い影 (直接光 V=0) は、周囲の lit な拡散面 (天井/壁) からの
#      1 バウンスで 0 でない fill を得て持ち上がるか (分類 B/E)。
#
#   前提・理想化:
#   - バウンスは 1 回だけ (無限回のラジオシティではない)。反射は完全拡散 (ランバート)。
#   - バウンス面は一様な直接照度 E_d を受ける円盤として近似 (天井/床/壁の理想化)。
#   - バウンス積分では球遮蔽・相互遮蔽は入れない (1 次バウンスの簡略化)。
#   - 空間の直接光・影の積分は 20/21 と同じ Gauss-Legendre + ray-sphere。乱数なし。
# ============================================================
import numpy as np

_GL = {}


def gl(n):
    if n not in _GL:
        _GL[n] = np.polynomial.legendre.leggauss(n)
    return _GL[n]


def _norm(v, axis=-1):
    return np.linalg.norm(v, axis=axis, keepdims=True)


def sphere_blocked(Pb, to_light, r, occluders, eps=1e-6):
    b = Pb.shape[0]
    M = to_light.shape[1]
    blocked = np.zeros((b, M), dtype=bool)
    d = -to_light / r[..., None]
    for C, a in occluders:
        oc = Pb[:, None, :] - C[None, None, :]
        bcoef = (oc * d).sum(-1)
        ccoef = (oc * oc).sum(-1) - a * a
        disc = bcoef * bcoef - ccoef
        sq = np.sqrt(np.maximum(disc, 0.0))
        t_near = -bcoef - sq
        hit = (disc >= 0.0) & (t_near > eps) & (t_near < r - eps)
        blocked |= hit
    return blocked


def irradiance(emitters, P, N, occluders=(), chunk=16):
    P = np.atleast_2d(np.asarray(P, float))
    N = np.atleast_2d(np.asarray(N, float))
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
                tl = Pb[:, None, :] - X[None, :, :]
                r2 = (tl * tl).sum(-1)
                r = np.sqrt(r2)
                blocked = sphere_blocked(Pb, tl, r, occluders)
                V = ~blocked
                cs = (tl * Ns[None]).sum(-1) / r
                cr = ((-tl) * Nb[:, None, :]).sum(-1) / r
                geom = (L * W[None, :] * np.maximum(cs, 0) * np.maximum(cr, 0) / r2) * V
                val = geom.sum(1)
            else:
                X, I = em['X'], em['I']
                tl = Pb[:, None, :] - X[None, :, :]
                r2 = (tl * tl).sum(-1)
                r = np.sqrt(r2)
                blocked = sphere_blocked(Pb, tl, r, occluders)
                V = ~blocked[:, 0]
                cr = ((-tl) * Nb[:, None, :]).sum(-1) / r
                val = I * np.maximum(cr[:, 0], 0) / r2[:, 0] * V
            E[s:s + Pb.shape[0]] += val
            Ergb[s:s + Pb.shape[0]] += val[:, None] * np.asarray(col, float)[None, :]
    return E, Ergb


def disk_emitter(z0, normal_sign, R, E_d, refl, n_rho=72, n_th=72):
    """一様な直接照度 E_d を受ける拡散円盤の 1 バウンス光源 (L=E_d/π, color=反射率)。"""
    tr, wr = gl(n_rho)
    tt, wt = gl(n_th)
    rho_r = (R / 2) * (tr + 1)          # 極座標の半径 (反射率 refl とは別名)
    wrho = (R / 2) * wr
    theta = np.pi * (tt + 1)
    wtheta = np.pi * wt
    RHO, TH = np.meshgrid(rho_r, theta, indexing='ij')
    WR, WT = np.meshgrid(wrho, wtheta, indexing='ij')
    X = np.stack([RHO * np.cos(TH), RHO * np.sin(TH), np.full_like(RHO, z0)], axis=-1)
    Ns = np.zeros_like(X)
    Ns[..., 2] = float(normal_sign)
    W = RHO * WR * WT
    refl_arr = np.atleast_1d(np.asarray(refl, float))
    if refl_arr.size == 1:
        color = np.array([float(refl_arr[0])] * 3)
    else:
        color = refl_arr
    return dict(kind='area', X=X.reshape(-1, 3), Ns=Ns.reshape(-1, 3),
                W=W.reshape(-1), L=E_d / np.pi, color=color)


def point(pos, I, color=(1, 1, 1)):
    return dict(kind='point', X=np.asarray(pos, float)[None, :], I=float(I),
                color=np.asarray(color, float))


# ============================================================
# 1. バウンス輸送の解析検証: E_b = ρ E_d F, F = R²/(R²+h²)
# ============================================================
print("### 1. 拡散バウンス円盤の視野率 F = R²/(R²+h²) と照度 E_b = ρ E_d F")
print()
E_d = 100.0
rho_w = 0.8
print(f"直接照度 E_d={E_d:.0f} lux、白色反射率 ρ={rho_w}、バウンス輝度 L_b=ρE_d/π={rho_w*E_d/np.pi:.2f} cd/m²")
print()
print("| R [m] | h [m] | F 解析 | F 数値 | 相対差 | E_b 数値 [lux] | ρE_dF [lux] |")
print("|---|---|---|---|---|---|---|")
max_err = 0.0
for R, h in [(5.0, 1.0), (2.0, 1.0), (10.0, 0.5)]:
    disk = disk_emitter(0.0, +1, R, E_d, rho_w)
    P = np.array([[0.0, 0.0, h]])
    N = np.array([[0.0, 0.0, -1.0]])     # 床面のバウンスを下向き受面で測る
    _, Ergb = irradiance([disk], P, N)
    F_exact = R ** 2 / (R ** 2 + h ** 2)
    Eb_num = Ergb[0, 0]                  # 白色なので 3 チャネルとも ρE_dF
    F_num = Eb_num / (rho_w * E_d)
    rel = abs(F_num - F_exact) / F_exact
    max_err = max(max_err, rel)
    print(f"| {R:.1f} | {h:.1f} | {F_exact:.5f} | {F_num:.5f} | {rel:.2e} | "
          f"{Eb_num:.2f} | {rho_w*E_d*F_exact:.2f} |")
print()

# 色滲み: 赤みの床 ρ=(0.8,0.3,0.2)
rho_c = np.array([0.8, 0.3, 0.2])
R, h = 5.0, 1.0
disk_c = disk_emitter(0.0, +1, R, E_d, rho_c)
P = np.array([[0.0, 0.0, h]])
N = np.array([[0.0, 0.0, -1.0]])
_, Ergb_c = irradiance([disk_c], P, N)
F_exact = R ** 2 / (R ** 2 + h ** 2)
expected = E_d * F_exact * rho_c
ratios = Ergb_c[0] / Ergb_c[0].sum()
exp_ratios = expected / expected.sum()
print("色付きバウンス面 ρ=(0.8,0.3,0.2) の受面 RGB: "
      f"({Ergb_c[0,0]:.1f},{Ergb_c[0,1]:.1f},{Ergb_c[0,2]:.1f}) lux、"
      f"期待 E_d F ρ = ({expected[0]:.1f},{expected[1]:.1f},{expected[2]:.1f})。")
print(f"RGB 比 {ratios.round(3)} vs ρ 比 {exp_ratios.round(3)} (赤>緑>青 の色滲み)。")
print()

assert max_err < 5e-3, "バウンス円盤の視野率は解析 F=R²/(R²+h²) に一致"
assert R ** 2 / (R ** 2 + 0.5 ** 2) > 0.99, "大きな面・近接で F→1 (無限床/天井)"
assert np.allclose(Ergb_c[0], expected, rtol=5e-3), "色付きバウンスは E_d F ρ_rgb"
assert Ergb_c[0, 0] > Ergb_c[0, 1] > Ergb_c[0, 2], "赤い反射面の色滲み (R>G>B)"
print("assert (1): すべて通過")
print()

# ============================================================
# 2. 影の fill: 直接光 0 のアンブラ + 天井 1 バウンス
# ============================================================
print("### 2. 黒い影の 1 バウンス fill (21 の点光源+球、天井反射)")
print()
H_L, I_L = 3.0, 100.0
C_S, A_S = np.array([0.0, 0.0, 1.5]), 0.2
lamp = point((0.0, 0.0, H_L), I_L)
occ = [(C_S, A_S)]
P_floor = np.array([[0.0, 0.0, 0.0]])
N_floor = np.array([[0.0, 0.0, 1.0]])

E_unblocked, _ = irradiance([lamp], P_floor, N_floor, occluders=())
E_direct, _ = irradiance([lamp], P_floor, N_floor, occluders=occ)

# 天井: ランプ直上 z=4, ランプから 1 m。等方点なので天井直接照度 E_dc=I/1²=100 lux。
# 白色 ρ_c=0.8、半径 Rc=3 の下向き円盤として天井バウンスを近似。
Hc, Rc, rho_c = 4.0, 3.0, 0.8
E_dc = I_L / (Hc - H_L) ** 2
ceiling = disk_emitter(Hc, -1, Rc, E_dc, rho_c)
E_bounce, Ergb_b = irradiance([ceiling], P_floor, N_floor)
Fc = Rc ** 2 / (Rc ** 2 + Hc ** 2)
bounce_exact = rho_c * E_dc * Fc

print(f"床の影の中心 (x=0): 遮蔽なし直接光 {E_unblocked[0]:.2f} lux、球遮蔽で {E_direct[0]:.2e} lux (21 のアンブラ)。")
print(f"天井: z={Hc:.0f} m, ランプから {Hc-H_L:.0f} m, 天井直接照度 {E_dc:.0f} lux, "
      f"ρ={rho_c}, 円盤 R={Rc:.0f} m, F_c={Fc:.3f}。")
print(f"1 バウンス fill = {Ergb_b[0,0]:.1f} lux (解析 ρE_dcF_c = {bounce_exact:.1f})、"
      f"GI なしの影 {E_direct[0]:.1e} → GI あり合計 {E_direct[0]+Ergb_b[0,0]:.1f} lux。")
print()

assert abs(E_unblocked[0] - I_L / H_L ** 2) < 1e-8, "遮蔽なしは点光源の逆二乗 E=I/H²"
assert E_direct[0] < 1e-9, "球の影の中心で直接光は 0 (21 と同じ)"
assert abs(Ergb_b[0, 0] - bounce_exact) / bounce_exact < 5e-3, "天井バウンスは ρE_dcF_c"
assert Ergb_b[0, 0] > 10.0, "1 バウンスで黒い影が持ち上がる (fill>0)"
assert (E_direct[0] + Ergb_b[0, 0]) > E_direct[0] + 10.0, "GI は影の照度を増やす"
print("assert (2): すべて通過")
print()
print("assert: すべて通過")
