# ============================================================
# 26-render-3d: 統合 3D 照明モデルの画像化 (直接光 + 色 + 影)
#
#   20 (直接光・面/点光源・Φ=πAL) と 21 (遮蔽・硬い影) の検証済みコアを 1 つに
#  まとめ、床面の照度場をトーンマップして PPM (P3 テキスト画像) として出力する。
#   新しい物理主張はない (統合・可視化, 分類 E)。物理の恒等検証は 20/21/24/25。
#
#   出力 (このディレクトリに生成、repo にはコミットしない):
#     render_shadow.ppm ... 点光源 + 球遮蔽の硬い影 (21 のジオメトリ)
#     render_room.ppm   ... LED パネル (冷色) + 電球 (暖色) の色付き光プール
#   PPM はテキストなので標準ライブラリのみで書け、画像ビューアで開ける。
#   GI の持ち上げ (24/25) と熱ちらつき (22/23) は画像には未統合 (直接光のみ)。
# ============================================================
import os
import numpy as np

_GL = {}


def gl(n):
    if n not in _GL:
        _GL[n] = np.polynomial.legendre.leggauss(n)
    return _GL[n]


def _norm(v, axis=-1):
    return np.linalg.norm(v, axis=axis, keepdims=True)


def basis(axis):
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    tmp = np.array([0., 0., 1.]) if abs(a[2]) < 0.9 else np.array([1., 0., 0.])
    u = np.cross(a, tmp); u /= np.linalg.norm(u)
    v = np.cross(a, u); v /= np.linalg.norm(v)
    return a, u, v


def rect(center, normal, tangent, h1, h2, L, color, n1=32, n2=32):
    n = np.asarray(normal, float); n /= np.linalg.norm(n)
    t1 = np.asarray(tangent, float)
    t1 = t1 - n * np.dot(t1, n); t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1); t2 /= np.linalg.norm(t2)
    tu, wu = gl(n1); tv, wv = gl(n2)
    U, V = np.meshgrid(h1 * tu, h2 * tv, indexing='ij')
    WU, WV = np.meshgrid(h1 * wu, h2 * wv, indexing='ij')
    X = np.asarray(center, float) + t1 * U[..., None] + t2 * V[..., None]
    return dict(kind='area', X=X.reshape(-1, 3),
                Ns=np.broadcast_to(n, X.shape).copy().reshape(-1, 3),
                W=(WU * WV).reshape(-1), L=float(L), color=np.asarray(color, float))


def point(pos, I, color=(1, 1, 1)):
    return dict(kind='point', X=np.asarray(pos, float)[None, :], I=float(I),
                color=np.asarray(color, float))


def sphere_blocked(Pb, to_light, r, occluders, eps=1e-6):
    b, M = Pb.shape[0], to_light.shape[1]
    blocked = np.zeros((b, M), dtype=bool)
    d = -to_light / r[..., None]
    for C, a in occluders:
        oc = Pb[:, None, :] - C[None, None, :]
        bcoef = (oc * d).sum(-1)
        ccoef = (oc * oc).sum(-1) - a * a
        disc = bcoef * bcoef - ccoef
        sq = np.sqrt(np.maximum(disc, 0.0))
        t_near = -bcoef - sq
        blocked |= (disc >= 0) & (t_near > eps) & (t_near < r - eps)
    return blocked


def irradiance(emitters, P, N, occluders=(), chunk=64):
    P = np.atleast_2d(np.asarray(P, float)); N = np.atleast_2d(np.asarray(N, float))
    N = N / _norm(N, axis=1)
    B = P.shape[0]; E = np.zeros(B); Ergb = np.zeros((B, 3))
    for s in range(0, B, chunk):
        Pb, Nb = P[s:s + chunk], N[s:s + chunk]
        for em in emitters:
            col = em['color']
            if em['kind'] == 'area':
                X, Ns, W, L = em['X'], em['Ns'], em['W'], em['L']
                tl = Pb[:, None, :] - X[None, :, :]
                r2 = (tl * tl).sum(-1); r = np.sqrt(r2)
                V = ~sphere_blocked(Pb, tl, r, occluders)
                cs = (tl * Ns[None]).sum(-1) / r
                cr = ((-tl) * Nb[:, None, :]).sum(-1) / r
                val = (L * W[None, :] * np.maximum(cs, 0) * np.maximum(cr, 0) / r2) * V
                val = val.sum(1)
            else:
                X, I = em['X'], em['I']
                tl = Pb[:, None, :] - X[None, :, :]
                r2 = (tl * tl).sum(-1); r = np.sqrt(r2)
                V = ~sphere_blocked(Pb, tl, r, occluders)[:, 0]
                cr = ((-tl) * Nb[:, None, :]).sum(-1) / r
                val = I * np.maximum(cr[:, 0], 0) / r2[:, 0] * V
            E[s:s + Pb.shape[0]] += val
            Ergb[s:s + Pb.shape[0]] += val[:, None] * np.asarray(col, float)[None, :]
    return E, Ergb


def floor_grid(n=64, span=3.0):
    g = np.linspace(-span, span, n)
    GX, GY = np.meshgrid(g, g, indexing='xy')
    P = np.stack([GX.ravel(), GY.ravel(), np.zeros(GX.size)], 1)
    N = np.tile([0., 0., 1.], (P.shape[0], 1))
    return g, P, N


def tonemap(Ergb, E, pct=99.0):
    pos = E[E > 1e-9]
    p99 = np.percentile(pos, pct) if pos.size else 1.0
    scale = 1.0 / (p99 + 1e-9)
    return np.clip(np.clip(Ergb * scale, 0, 1) ** (1 / 2.2), 0, 1), scale


def write_ppm(path, img, n):
    rgb = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    lines = ["P3", f"{n} {n}", "255"]
    for row in rgb.reshape(n, n, 3):
        lines.append(" ".join(str(int(v)) for px in row for v in px))
    with open(path, "w", encoding="ascii") as f:
        f.write("\n".join(lines))
    return os.path.getsize(path)


def patch_mean(img, n, ic, jc, rad=3):
    a, b = max(ic - rad, 0), min(ic + rad + 1, n)
    c, d = max(jc - rad, 0), min(jc + rad + 1, n)
    return img.reshape(n, n, 3)[a:b, c:d].mean() * 255.0


HERE = os.path.dirname(os.path.abspath(__file__))
print("### 統合 3D 照明モデルのレンダリング (直接光 + 色 + 影, PPM 出力)")
print()

# ---- シーン A: 21 の硬い影 (点光源 + 球) ----
g, P, N = floor_grid(64)
n = g.size
ic = int(np.argmin(np.abs(g - 0.0)))
key = point((0.0, 0.0, 3.0), 100.0, (1.0, 1.0, 1.0))
occ = [(np.array([0.0, 0.0, 1.5]), 0.2)]
Es, Rs = irradiance([key], P, N, occluders=occ)
imgs, scales = tonemap(Rs, Es)
f_shadow = os.path.join(HERE, "render_shadow.ppm")
bytes_s = write_ppm(f_shadow, imgs, n)
E_shadow_c = Es.reshape(n, n)[ic, ic]
jx = int(np.argmin(np.abs(g - 0.6)))
E_lit = Es.reshape(n, n)[ic, jx]
dark_px = patch_mean(imgs, n, ic, ic)
ring_px = patch_mean(imgs, n, ic, jx)

# ---- シーン B: 色付き 2 灯の部屋 (影なし直接光) ----
panel = rect((1.2, 0, 2.4), (0, 0, -1), (1, 0, 0), .3, .3, 2860.0, (.90, .95, 1.00))
bulb = point((-1.4, 0, 1.2), 64.1, (1.0, .72, .45))
Er, Rr = irradiance([panel, bulb], P, N, occluders=())
imgr, scaler = tonemap(Rr, Er)
f_room = os.path.join(HERE, "render_room.ppm")
bytes_r = write_ppm(f_room, imgr, n)
jp = int(np.argmin(np.abs(g - 1.2)))
jb = int(np.argmin(np.abs(g + 1.4)))
panel_rgb = Rr.reshape(n, n, 3)[ic, jp]
bulb_rgb = Rr.reshape(n, n, 3)[ic, jb]

print("| シーン | E 最大 [lux] | E 平均 [lux] | 要点 | 出力 | サイズ [bytes] |")
print("|---|---|---|---|---|---|")
print(f"| A 硬い影 | {Es.max():.1f} | {Es.mean():.1f} | 影中心 E={E_shadow_c:.2e}, 外 {E_lit:.1f} lux, 画素 暗 {dark_px:.0f}/明 {ring_px:.0f} | render_shadow.ppm | {bytes_s} |")
print(f"| B 色付き 2 灯 | {Er.max():.0f} | {Er.mean():.0f} | パネル下 RGB=({panel_rgb[0]:.0f},{panel_rgb[1]:.0f},{panel_rgb[2]:.0f}), 電球下=({bulb_rgb[0]:.0f},{bulb_rgb[1]:.0f},{bulb_rgb[2]:.0f}) | render_room.ppm | {bytes_r} |")
print()
print(f"PPM P3 {n}x{n} を生成。トーンマップは p99={1/scales:.1f} lux を 0.8 に正規化してガンマ 2.2。")
print("影は直接光のみでは黒 (21)。1 バウンス GI の持ち上げは 24/25、熱ちらつきは 22/23 が別途検証。")
print()

with open(f_shadow) as f:
    assert f.readline().strip() == "P3", "shadow PPM は P3"
with open(f_room) as f:
    assert f.readline().strip() == "P3", "room PPM は P3"
assert bytes_s > 1000 and bytes_r > 1000, "画像が書けている"
assert E_shadow_c < 1e-6, "影の中心は直接光 0 (21 のアンブラ)"
assert E_lit > 5.0, "影の外は点灯 (21 では x=0.6 で 10.5 lux)"
assert dark_px < 60 and ring_px > 100, f"画像で影が暗く縁が明るい (暗 {dark_px:.0f}, 明 {ring_px:.0f})"
assert Er.max() > 100.0, "LED パネルで床が 100 lux 超"
assert panel_rgb[2] >= panel_rgb[0], "パネルは冷色 (B>=R)"
assert bulb_rgb[0] > bulb_rgb[2], "電球は暖色 (R>B)"
assert np.isfinite(Es).all() and np.isfinite(Er).all(), "照度は有限"
print("assert: すべて通過")
