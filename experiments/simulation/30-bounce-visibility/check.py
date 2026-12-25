# ============================================================
# 30-bounce-visibility: GI バウンスレイの遮蔽と影 fill の崩れ条件
#
#   24 の 1 バウンス GI fill (天井 ρE_dcF_c = 28.8 lux) は「バウンス積分に
#   球遮蔽・相互遮蔽を入れない」理想化だった。27/29 は MC 面光源 + shadow ray
#   と重要度サンプリングで、影 V と GI 項を残差分散/NEE/パストレーシングの
#   動機として挙げた。ここでは影の中心 (直接 V=0) に届く天井バウンスの経路
#   P→天井 Q を球が遮蔽するかを shadow ray で判定し、
#     1. 遮蔽なしなら 24 の 28.8 を決定論 GL 積分と MC で再現するか (A/C)。
#     2. 球がバウンスレイを隠すと fill は解析視野率 F_c - a²/d² だけ下がり、
#        遮蔽を無視した 24 の近似が過大側に外れる誤差と破綻条件を出す (B/E)。
#
#   幾何 (21/24 と同じ): 床 P=(0,0,0), N=+z。点光源 (0,0,3), I=100 cd。
#     球 C=(0,0,1.5), a=0.2 (黒い遮蔽物, 反射なし)。天井 z=4, R=3 の下向き
#     拡散円盤, 一様直接照度 E_dc=I/(4-3)²=100 lux, ρ_c=0.8, F_c=R²/(R²+H²)=.36。
#   球は光源 z=3 より下・天井 z=4 より手前にあり、光源→天井は遮蔽しない
#   (天井 E_dc は 100 のまま)。球が遮蔽するのは床 P↔天井 Q のバウンスレイ。
#
#   解析: P から球は半角 α=asin(a/d) (d=|C-P|=1.5) のシルエット円錐に見え、
#   その cosine 重み視野率は F_block=sin²α=a²/d² (同軸円錐)。α<θ_disk で
#   円錐全体が天井円盤の内側なら F_vis=F_c-F_block, E_fill=ρE_dc F_vis。
#
#   前提: 完全拡散・一様輝度天井 L_c=ρE_dc/π, 1 バウンスのみ (24 と同じ)。
#   球は黒い遮蔽物でバウンス/反射しない。乱数 seed 固定, numpy のみ。
# ============================================================
import numpy as np

np.random.seed(42)

# ---- 共通の物理定数 (24/27 と同じ) ----
E_DC = 100.0          # 天井の直接照度 [lux] (点光源 100 cd, 1 m)
RHO_C = 0.8           # 天井反射率
LC = RHO_C * E_DC / np.pi   # 天井バウンス輝度 [cd/m²]
HC, RC = 4.0, 3.0     # 天井円盤 z, 半径
H_L, I_L = 3.0, 100.0 # 点光源
CZ, A_S = 1.5, 0.2    # 球の中心 z, 半径
D_S = CZ              # 床 P=0 から球中心までの距離 d=1.5
P_FLOOR = np.array([[0.0, 0.0, 0.0]])
N_FLOOR = np.array([[0.0, 0.0, 1.0]])
OCC = [(np.array([0.0, 0.0, CZ]), A_S)]


# ============================================================
# 決定論 GL 積分器 (24 から。occluders を渡すとバウンスレイ遮蔽 V が入る)
# ============================================================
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
                V = ~sphere_blocked(Pb, tl, r, occluders)
                cs = (tl * Ns[None]).sum(-1) / r
                cr = ((-tl) * Nb[:, None, :]).sum(-1) / r
                geom = (L * W[None, :] * np.maximum(cs, 0) * np.maximum(cr, 0) / r2) * V
                val = geom.sum(1)
            else:
                X, I = em['X'], em['I']
                tl = Pb[:, None, :] - X[None, :, :]
                r2 = (tl * tl).sum(-1)
                r = np.sqrt(r2)
                V = ~sphere_blocked(Pb, tl, r, occluders)[:, 0]
                cr = ((-tl) * Nb[:, None, :]).sum(-1) / r
                val = I * np.maximum(cr[:, 0], 0) / r2[:, 0] * V
            E[s:s + Pb.shape[0]] += val
            Ergb[s:s + Pb.shape[0]] += val[:, None] * np.asarray(col, float)[None, :]
    return E, Ergb


def disk_emitter(z0, normal_sign, R, E_d, refl, n_rho=72, n_th=72):
    tr, wr = gl(n_rho)
    tt, wt = gl(n_th)
    rho_r = (R / 2) * (tr + 1)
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
    color = np.array([float(refl_arr[0])] * 3) if refl_arr.size == 1 else refl_arr
    return dict(kind='area', X=X.reshape(-1, 3), Ns=Ns.reshape(-1, 3),
                W=W.reshape(-1), L=E_d / np.pi, color=color)


def point(pos, I, color=(1, 1, 1)):
    return dict(kind='point', X=np.asarray(pos, float)[None, :], I=float(I),
                color=np.asarray(color, float))


# ---- MC 天井サンプリング + バウンス shadow ray (27 と同じ極座標・二次方程式) ----
def sample_ceiling(N, R=RC, H=HC, L=LC):
    u = np.random.rand(N)
    v = np.random.rand(N)
    rho = R * np.sqrt(u)
    th = 2 * np.pi * v
    x = rho * np.cos(th)
    y = rho * np.sin(th)
    r2 = rho ** 2 + H ** 2
    r = np.sqrt(r2)
    cos_h = H / r
    G = L * cos_h * cos_h / r2          # = L H²/(ρ²+H²)²
    A = np.pi * R ** 2
    X = np.stack([x, y, np.full(N, H)], axis=1)
    return X, G, A, r


def bounce_visibility(X, r, Cz=CZ, a=A_S, eps=1e-6):
    """受点 O=原点 → 天井サンプル X のバウンスレイが球 (0,0,Cz),a に当たるか。
    当たれば V=0 (バウンス遮蔽), 外れれば V=1。21/24/27 と同じ ray-sphere。"""
    d = X / r[:, None]
    C = np.array([0.0, 0.0, Cz])
    oc = -C
    b = (oc[None, :] * d).sum(1)
    c = (oc * oc).sum() - a * a
    disc = b * b - c
    sq = np.sqrt(np.maximum(disc, 0.0))
    t_near = -b - sq
    hit = (disc >= 0) & (t_near > eps) & (t_near < r - eps)
    return (~hit).astype(float)


# ============================================================
# 0. 前提: 影の中心の直接光は 0 (21/24 と同じ)
# ============================================================
lamp = point((0.0, 0.0, H_L), I_L)
E_unblocked, _ = irradiance([lamp], P_FLOOR, N_FLOOR, occluders=())
E_direct, _ = irradiance([lamp], P_FLOOR, N_FLOOR, occluders=OCC)
print("### 0. 影の中心の直接光 (点光源+球, 21/24 の再確認)")
print()
print(f"遮蔽なし直接光 {E_unblocked[0]:.2f} lux (=I/H²={I_L/H_L**2:.2f})、"
      f"球遮蔽で {E_direct[0]:.2e} lux (アンブラ, V=0)。")
print()
assert abs(E_unblocked[0] - I_L / H_L ** 2) < 1e-6, "遮蔽なしは逆二乗 E=I/H²"
assert E_direct[0] < 1e-9, "球の影の中心で直接光は 0"

# ============================================================
# 1. 遮蔽なし天井 fill 28.8 と、バウンス遮蔽あり fill (解析/GL/MC)
# ============================================================
Fc = RC ** 2 / (RC ** 2 + HC ** 2)
theta_disk = np.arctan2(RC, HC)
F_block = A_S ** 2 / D_S ** 2                 # = sin² α, 球シルエット円錐の視野率
F_vis = Fc - F_block
E_un_exact = RHO_C * E_DC * Fc               # 28.8 (24)
E_occ_exact = RHO_C * E_DC * F_vis           # 球が P↔天井 を遮蔽した fill

ceiling = disk_emitter(HC, -1, RC, E_DC, RHO_C)
_, Ergb_un = irradiance([ceiling], P_FLOOR, N_FLOOR, occluders=())
_, Ergb_occ = irradiance([ceiling], P_FLOOR, N_FLOOR, occluders=OCC)
E_gl_un = Ergb_un[0, 0]
E_gl_occ = Ergb_occ[0, 0]

print("### 1. 1 バウンス天井 fill: 遮蔽なし (24) とバウンスレイ遮蔽あり")
print()
print(f"天井 z={HC:.0f}, R={RC:.0f}, E_dc={E_DC:.0f}, ρ={RHO_C}, F_c={Fc:.3f}。"
      f"球 C_z={CZ}, a={A_S}, d={D_S}。")
print(f"球シルエット半角 α=asin(a/d)={np.degrees(np.arcsin(A_S/D_S)):.2f}° "
      f"(天井円盤の角半径 {np.degrees(theta_disk):.2f}° より内側)。")
print()
print("| 量 | 遮蔽なし | バウンス遮蔽あり |")
print("|---|---|---|")
print(f"| 解析視野率 | F_c={Fc:.4f} | F_c−a²/d²={F_vis:.4f} (F_block={F_block:.5f}) |")
print(f"| 解析 fill [lux] | {E_un_exact:.2f} | {E_occ_exact:.2f} |")
print(f"| 決定論 GL+V [lux] | {E_gl_un:.2f} | {E_gl_occ:.2f} |")
print()
print(f"24 の遮蔽なし近似 {E_un_exact:.1f} lux は、球のバウンス遮蔽を入れると "
      f"{E_occ_exact:.2f} lux に下がる (過大評価 {E_un_exact/E_occ_exact-1:+.1%}、"
      f"遮蔽視野率 {F_block/Fc:.1%} 分)。GL 決定論積分は遮蔽なし {E_gl_un:.2f} / "
      f"あり {E_gl_occ:.2f} lux。")
print()

assert abs(E_gl_un - E_un_exact) / E_un_exact < 5e-3, "遮蔽なし GL は 24 の 28.8"
assert abs(E_gl_occ - E_occ_exact) / E_occ_exact < 0.03, "遮蔽あり GL+V も解析 F_c-a²/d² に近い"
assert abs(E_un_exact - 28.8) < 1e-9
assert F_block < Fc, "球の遮蔽円錐は天井円盤の内側 (F_block<F_c)"
assert np.arcsin(A_S / D_S) < theta_disk, "α<θ_disk で F_block=a²/d² がそのまま使える"

# ---- MC 不偏性・分散 (遮蔽なし/あり) ----
print("### 2. MC バウンス shadow ray の不偏性と 1/√N 則")
print()
print("| N/試行 | 試行 | 遮蔽なし平均 | RMSE | 遮蔽あり平均 | RMSE | あり/なし |")
print("|---|---|---|---|---|---|---|")
Ns = [64, 256, 1024, 4096]
Nt = {64: 100, 256: 80, 1024: 40, 4096: 20}
rmse_occ = {}
mu_un = mu_oc = None
for N in Ns:
    eu, eo = [], []
    for _ in range(Nt[N]):
        X, G, A, r = sample_ceiling(N)
        V = bounce_visibility(X, r)
        eu.append(A * G.mean())
        eo.append(A * (G * V).mean())
    eu, eo = np.array(eu), np.array(eo)
    mu_un, mu_oc = eu.mean(), eo.mean()
    ru = np.sqrt(((eu - E_un_exact) ** 2).mean())
    ro = np.sqrt(((eo - E_occ_exact) ** 2).mean())
    rmse_occ[N] = ro
    print(f"| {N} | {Nt[N]} | {mu_un:7.3f} | {ru:5.3f} | {mu_oc:7.3f} | {ro:5.3f} | {mu_oc/mu_un:6.3f} |")
print()
slope = np.polyfit(np.log(Ns), np.log([rmse_occ[n] for n in Ns]), 1)[0]
ratio = rmse_occ[64] / max(rmse_occ[4096], 1e-12)
drop_frac = (mu_un - mu_oc) / mu_un
print(f"N=4096×20: 遮蔽なし {mu_un:.2f} (解析 {E_un_exact:.1f})、遮蔽あり {mu_oc:.2f} "
      f"(解析 {E_occ_exact:.2f})。MC の落ち込み率 {drop_frac:.3f} は解析 "
      f"F_block/F_c={F_block/Fc:.3f} に一致。RMSE 比 64/4096={ratio:.1f}、"
      f"log-slope={slope:.2f} (~-0.5)。")
print()

assert abs(mu_un - E_un_exact) / E_un_exact < 0.05, "MC 遮蔽なしは 28.8 に不偏"
assert abs(mu_oc - E_occ_exact) / E_occ_exact < 0.05, "MC 遮蔽ありは F_c-a²/d² に不偏"
assert mu_oc < mu_un, "バウンス遮蔽で fill は下がる"
assert abs(drop_frac - F_block / Fc) < 0.03, "MC の遮蔽率は解析シルエット視野率"
assert -0.8 < slope < -0.25, f"RMSE は ~N^-0.5 (slope {slope:.2f})"
assert ratio > 3.0, "RMSE は N とともに減少 (1/√N)"
print("assert (1)(2): すべて通過")
print()

# ============================================================
# 3. 破綻条件: 球を大きくすると遮蔽なし近似 28.8 は過大側に外れる
# ============================================================
print("### 3. 遮蔽を無視した 1 バウンス近似 (24) の誤差と破綻条件 (d=1.5 固定)")
print()
print("| a [m] | α [°] | F_block=(a/d)² | F_vis | E_fill 遮蔽あり [lux] | 遮蔽なし 28.8 との比 |")
print("|---|---|---|---|---|---|")
prev = np.inf
for a in [0.1, 0.2, 0.4, 0.8]:
    alpha = np.degrees(np.arcsin(a / D_S))
    fb = (a / D_S) ** 2
    fv = Fc - fb
    e_occ = RHO_C * E_DC * fv
    over = E_un_exact / e_occ
    print(f"| {a:.1f} | {alpha:5.2f} | {fb:.4f} | {fv:.4f} | {e_occ:6.2f} | {over:5.2f}× |")
    assert alpha < np.degrees(theta_disk), "a<0.9 で円錐は天井円盤内 (式の適用域)"
    assert e_occ < prev, "a を大きくすると可視 fill は単調減少"
    prev = e_occ
    if abs(a - 0.2) < 1e-9:
        assert abs(e_occ - E_occ_exact) < 1e-9 and abs(e_occ - 27.38) < 0.05
    if abs(a - 0.8) < 1e-9:
        assert over > 3.0, "大きな遮蔽物では遮蔽なし近似が 3 倍超過大 (破綻)"
print()
print("a/d が小さい (球が遠く小さい) うちは F_block/F_c が小さく 24 の遮蔽なし近似は")
print("数% の過大で済むが、a/d→sin θ_disk=0.6 (a→0.9) で遮蔽円錐が天井円盤を覆い")
print("fill は 0 に近づく。遮蔽なしの ρE_dcF_c=28.8 はこの効果を一切含まず、")
print("バウンスレイの shadow ray (MC V) または解析視野率の差が要る。")
print()
print("assert: すべて通過")
