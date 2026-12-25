# ============================================================
# 21-occlusion-shadows: 3D 直接光シミュレータに遮蔽・影を追加
#
#   問い:
#   1. 光源と受面の間に遮蔽物 (球) があるとき、ray-sphere 可視判定で
#      硬い影 (点光源) を再現できるか。影の境界は相似比 (接線の条件)
#      R_sh = a H / sqrt((H-z_s)^2 - a^2) と一致するか (分類 A/B)。
#   2. 面光源 (LED パネル) では影は柔らかくなる。光源を大きくすると
#      アンブラ (完全影) は小さく、ペナンブラ (半影) は広くなるか (B/E)。
#
#   前提 (20 と同じ理想化):
#   - 光源は一様輝度 L [cd/m²] のランバート面 (矩形・片面) または等方点 I [cd]。
#   - 受面は床 z=0・法線 +z。遮蔽物は半径 a の球 (中心 C)。球以外の相互反射・
#     大気減衰・ガラスの屈折はなし。影は光源サンプルと受点の間の線分が球に
#     当たるか (V=0) だけで判定する (1 次の直接光のみ)。
#   - 数値積分は Gauss-Legendre。面光源の可視率 f_vis は面積重み W で平均。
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
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    tmp = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(a, tmp)
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    v /= np.linalg.norm(v)
    return a, u, v


def rect(center, normal, tangent, h1, h2, L, color=(1.0, 1.0, 1.0),
         n1=36, n2=36):
    n = np.asarray(normal, dtype=float)
    n /= np.linalg.norm(n)
    t1 = np.asarray(tangent, dtype=float)
    t1 = t1 - n * np.dot(t1, n)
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
    W = WU * WV
    return dict(kind='area', X=X.reshape(-1, 3), Ns=Ns.reshape(-1, 3),
                W=W.reshape(-1), L=float(L),
                color=np.asarray(color, dtype=float))


def point(pos, I, color=(1.0, 1.0, 1.0)):
    return dict(kind='point', X=np.asarray(pos, dtype=float)[None, :],
                I=float(I), color=np.asarray(color, dtype=float))


def sphere(center, radius):
    return (np.asarray(center, dtype=float), float(radius))


def sphere_blocked(Pb, to_light, r, occluders, eps=1e-6):
    """受点 Pb (b,3) から光源サンプルへの線分が球遮蔽物に当たるか。

    to_light = Pb[:,None,:] - X[None,:,:] (光源→受面ベクトル)。
    レイの原点は受点 P、方向は光源へ向かう d = -to_light/r。
    球 |O + t d - C|² = a² の近い方の正の根 t_near が (eps, r-eps) にあれば遮蔽。
    """
    b = Pb.shape[0]
    M = to_light.shape[1]
    blocked = np.zeros((b, M), dtype=bool)
    d = -to_light / r[..., None]                 # 受面 → 光源 の単位ベクトル
    for C, a in occluders:
        oc = Pb[:, None, :] - C[None, None, :]   # O - C (b,1,3)
        bcoef = (oc * d).sum(-1)                 # oc・d (b,M)
        ccoef = (oc * oc).sum(-1) - a * a        # |oc|² - a² (b,1)
        disc = bcoef * bcoef - ccoef             # 判別式 (b,M)
        sq = np.sqrt(np.maximum(disc, 0.0))
        t_near = -bcoef - sq
        hit = (disc >= 0.0) & (t_near > eps) & (t_near < r - eps)
        blocked |= hit
    return blocked


def point_irradiance(P, N, light, occluders=(), chunk=32):
    """等方点光源の照度 E (B,) と可視フラグ V (B,)。遮蔽球があれば影で 0。"""
    P = np.atleast_2d(np.asarray(P, dtype=float))
    N = np.atleast_2d(np.asarray(N, dtype=float))
    N = N / _norm(N, axis=1)
    X, I = light['X'], light['I']
    B = P.shape[0]
    E = np.zeros(B)
    Vout = np.ones(B)
    for s in range(0, B, chunk):
        Pb, Nb = P[s:s + chunk], N[s:s + chunk]
        to_light = Pb[:, None, :] - X[None, :, :]   # (b,1,3)
        r2 = (to_light * to_light).sum(-1)
        r = np.sqrt(r2)
        blocked = sphere_blocked(Pb, to_light, r, occluders)  # (b,1)
        V = ~blocked[:, 0]
        cos_r = ((-to_light) * Nb[:, None, :]).sum(-1) / r    # (b,1)
        val = I * np.maximum(cos_r[:, 0], 0.0) / r2[:, 0] * V
        E[s:s + Pb.shape[0]] = val
        Vout[s:s + Pb.shape[0]] = V.astype(float)
    return E, Vout


def panel_irradiance(P, N, panel, occluders=(), chunk=16):
    """矩形面光源の照度 E (B,) と面積重み付き可視率 fvis (B,)。"""
    P = np.atleast_2d(np.asarray(P, dtype=float))
    N = np.atleast_2d(np.asarray(N, dtype=float))
    N = N / _norm(N, axis=1)
    X, Ns, W, L = panel['X'], panel['Ns'], panel['W'], panel['L']
    B = P.shape[0]
    E = np.zeros(B)
    fv = np.zeros(B)
    Wsum = W.sum()
    for s in range(0, B, chunk):
        Pb, Nb = P[s:s + chunk], N[s:s + chunk]
        to_light = Pb[:, None, :] - X[None, :, :]   # (b,M,3) 光源→受面
        r2 = (to_light * to_light).sum(-1)
        r = np.sqrt(r2)
        blocked = sphere_blocked(Pb, to_light, r, occluders)  # (b,M)
        V = ~blocked
        cos_s = (to_light * Ns[None, :, :]).sum(-1) / r
        cos_r = ((-to_light) * Nb[:, None, :]).sum(-1) / r
        geom = (L * W[None, :] * np.maximum(cos_s, 0.0)
                * np.maximum(cos_r, 0.0) / r2)
        Ev = geom * V
        E[s:s + Pb.shape[0]] = Ev.sum(1)
        fv[s:s + Pb.shape[0]] = (W[None, :] * V).sum(1) / Wsum
    return E, fv


# ============================================================
# 1. 点光源 + 球遮蔽物: 硬い影と相似比の影半径
# ============================================================
print("### 1. 点光源の硬い影 (球遮蔽物) と影の境界")
print()

H = 3.0          # 光源の高さ
ZS = 1.5         # 球の中心の高さ
A = 0.2          # 球の半径
I_L = 100.0      # 光度 [cd]
light = point((0.0, 0.0, H), I_L)
occ = [sphere((0.0, 0.0, ZS), A)]

# 相似比 (接線条件): 球中心から線分 PL までの距離 = a
#   |x|(H-z_s)/sqrt(x^2+H^2) = a  →  R_sh = a H / sqrt((H-z_s)^2 - a^2)
R_exact = A * H / np.sqrt((H - ZS) ** 2 - A ** 2)
R_approx = A * H / (H - ZS)

xf = np.linspace(0.0, 1.2, 241)
Pf = np.stack([xf, np.zeros_like(xf), np.zeros_like(xf)], axis=1)
Nf = np.tile(np.array([[0.0, 0.0, 1.0]]), (xf.size, 1))

E_no, _ = point_irradiance(Pf, Nf, light, ())
E_blk, V = point_irradiance(Pf, Nf, light, occ)
E_analytic = I_L * H / (xf ** 2 + H ** 2) ** 1.5

# 数値の影の縁: V が 0 (影) から 1 (点灯) に最初に変わる境界
lit = np.where(V > 0.5)[0]
first_lit = lit[0] if lit.size else xf.size - 1
x_block_last = xf[first_lit - 1] if first_lit > 0 else 0.0
x_lit_first = xf[first_lit]
edge_num = 0.5 * (x_block_last + x_lit_first)

print(f"光源 H={H} m, 球中心 z_s={ZS} m, 半径 a={A} m, I={I_L:.0f} cd")
print(f"影の半径 (相似・厳密) R_sh = {R_exact:.4f} m、近似 aH/(H-z_s) = {R_approx:.4f} m")
print(f"数値の影の縁 = {edge_num:.4f} m (格子 dx={xf[1]-xf[0]:.3f})")
print()
print("| 床の x [m] | 遮蔽なし E [lux] | 遮蔽あり E [lux] | 可視 V |")
print("|---|---|---|---|")
for xq in (0.0, 0.2, R_exact, 0.6, 1.0):
    i = int(np.argmin(np.abs(xf - xq)))
    print(f"| {xf[i]:.3f} | {E_no[i]:.3f} | {E_blk[i]:.3f} | {V[i]:.0f} |")
print()
print(f"x=0 (アンブラ中心): E={E_blk[0]:.2e} lux (完全遮蔽)。"
      f"x=1.0 (影の外): V={V[np.argmin(abs(xf-1.0))]:.0f}, "
      f"E={E_blk[np.argmin(abs(xf-1.0))]:.3f} vs 遮蔽なし {E_no[np.argmin(abs(xf-1.0))]:.3f}。")
print()

assert np.allclose(E_no, E_analytic, rtol=1e-8, atol=1e-10), "遮蔽なしは点光源の逆二乗+余弦則"
assert abs(R_exact - R_approx) / R_exact < 0.02, "a≪d で相似近似 aH/(H-z_s) は厳密式に近い"
assert abs(edge_num - R_exact) < 3.0 * (xf[1] - xf[0]) + 1e-9, "影の縁が相似比の半径と一致"
assert E_blk[0] < 1e-12 and V[0] < 0.5, "影の中心では完全に遮蔽される"
i_out = np.argmin(np.abs(xf - 1.0))
assert V[i_out] > 0.5 and abs(E_blk[i_out] - E_no[i_out]) / E_no[i_out] < 1e-8, "影の外では遮蔽なしと同じ"
print("assert (1): すべて通過")
print()

# ============================================================
# 2. 面光源の柔らかい影: アンブラとペナンブラ (光源サイズの効果)
# ============================================================
print("### 2. 面光源 (LED パネル) のアンブラ・ペナンブラと光源サイズ")
print()

HP = 3.0
ZS2 = 1.5
A2 = 0.15
Lp = 3000.0
# 球がパネルを覆う半径 (パネル面への投影像): a H_p / z_s = 0.30 m
cover = A2 * HP / ZS2

xs = np.linspace(0.0, 2.0, 81)
Ps = np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], axis=1)
Ns = np.tile(np.array([[0.0, 0.0, 1.0]]), (xs.size, 1))
occ2 = [sphere((0.0, 0.0, ZS2), A2)]


def soft_case(hp):
    pan = rect((0.0, 0.0, HP), (0, 0, -1), (1, 0, 0), hp, hp, Lp, n1=36, n2=36)
    E, fv = panel_irradiance(Ps, Ns, pan, occ2)
    return E, fv


E_s, fv_s = soft_case(0.12)   # 小さい光源 (cover 0.30 より十分小さい)
E_l, fv_l = soft_case(0.55)   # 大きい光源 (cover より大きく、中心でも回り込む)


def umbra_width(fv, thr=0.02):
    """fvis < thr が連続する x の最大幅 (中心 x=0 から)。"""
    dark = fv < thr
    if not dark[0]:
        return 0.0
    k = 0
    while k < xs.size and dark[k]:
        k += 1
    return xs[min(k, xs.size - 1)]


def x_cross(fv, level):
    """fvis が level を上回る最初の x (線形補間)。未到達なら NaN。"""
    for i in range(xs.size - 1):
        if fv[i] < level <= fv[i + 1]:
            t = (level - fv[i]) / (fv[i + 1] - fv[i])
            return xs[i] + t * (xs[i + 1] - xs[i])
    return np.nan


umb_s = umbra_width(fv_s)
umb_l = umbra_width(fv_l)
x95_s = x_cross(fv_s, 0.95)
x95_l = x_cross(fv_l, 0.95)
x02_s = x_cross(fv_s, 0.02)
x02_l = x_cross(fv_l, 0.02)
# ペナンブラ幅: アンブラ端 (0.02 を抜ける x) から ほぼ点灯 (0.95) まで
pen_s = (x95_s - (x02_s if not np.isnan(x02_s) else 0.0))
pen_l = (x95_l - (x02_l if not np.isnan(x02_l) else 0.0))

print(f"パネル高さ H_p={HP} m、球 z_s={ZS2} m・a={A2} m、パネル投影像の遮蔽半径 {cover:.2f} m")
print("小さいパネル半幅 0.12 m (1 辺 0.24 m) と大きいパネル半幅 0.55 m (1 辺 1.10 m)")
print()
print("| x [m] | fvis 小 | E 小 [lux] | fvis 大 | E 大 [lux] |")
print("|---|---|---|---|---|")
for xq in (0.0, 0.2, 0.4, 0.6, 1.0, 1.5, 2.0):
    i = int(np.argmin(np.abs(xs - xq)))
    print(f"| {xs[i]:.2f} | {fv_s[i]:.3f} | {E_s[i]:.1f} | {fv_l[i]:.3f} | {E_l[i]:.1f} |")
print()
print(f"中心 x=0 の可視率: 小 {fv_s[0]:.3f} (アンブラ)、大 {fv_l[0]:.3f} (光源が回り込み半影)。")
print(f"アンブラ幅 (fvis<0.02): 小 {umb_s:.2f} m、大 {umb_l:.2f} m。")
print(f"ペナンブラ幅 (0.02→0.95): 小 {pen_s:.2f} m、大 {pen_l:.2f} m。"
      f" 0.95 到達 x: 小 {x95_s:.2f}、大 {x95_l:.2f} m。")
print()

assert fv_s[0] < 0.02, "小さい光源では中心が完全影 (アンブラ)"
assert fv_l[0] > 0.05, "大きい光源では球がパネル全体を覆えず中心でも半影"
assert fv_s[-1] > 0.98 and fv_l[-1] > 0.98, "遠方では遮蔽なし"
assert umb_s > 0.1 and umb_l < umb_s, "大きい光源ほどアンブラは小さい (なくなる)"
assert pen_l > pen_s, "大きい光源ほどペナンブラ (半影の遷移幅) は広い"
print("assert (2): すべて通過")
print()
print("assert: すべて通過")
