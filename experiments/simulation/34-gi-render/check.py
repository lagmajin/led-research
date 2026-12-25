# ============================================================
# 34-gi-render: MC GI を統合した 3D レンダラ (黒い影のバウンス持ち上げ)
#
#   26 の直接光レンダラ (点光源+球の硬い影, PPM) は GI がなく影の中心が E=0 の
#   真っ黒だった。24/30 は 1 バウンス天井 GI とそのバウンスレイ遮蔽を解析/MC で
#   検証し、32 はロシアンルーレット複数バウンスとラジオシティ級数を MC で回復した。
#   ここでは検証済みの 1 バウンス MC GI をピクセル単位で床レンダリングに統合し、
#   「GI なし (直接のみ) / GI あり (直接+天井バウンス)」を同一露出で並べて
#   黒い影がバウンスで持ち上がるかを画像と数値で確かめる (分類 E 統合・可視化 + A/C)。
#
#   物理コア (変更なし):
#     - 直接光: 点光源 (0,0,3) I=100 cd, 球 C=(0,0,1.5) a=.2 の shadow ray (21/26/30)。
#     - GI: 天井 z=4 R=3 下向き拡散円盤, E_dc=I/(4-3)^2=100 lux, ρ=.8,
#       L_c=ρE_dc/π。一様面積サンプル pdf=1/A, バウンス shadow ray V_b 付き
#       E_gi = A mean[ L_c cos_s cos_r / r^2 V_b ] (27/30 と同じ MC 推定)。
#     - 球は光源 z=3 より下・天井 z=4 より手前。光源→天井は遮蔽しない (E_dc は 100)。
#   理想化: 1 バウンスのみ (複数バウンス/RR は 32)、天井は一様 E_dc・灰色、
#     N=64/ピクセルの MC ノイズ、トーンマップは両パネル共通の p99 露出+ガンマ 2.2。
#     乱数 seed 固定 (default_rng(0)), numpy のみ。PNG/PPM は生成物で repo にコミットしない。
# ============================================================
import os
import zlib
import struct
import numpy as np

rng = np.random.default_rng(0)

# ---- 床グリッド (26 と同じ span=3, 上向き法線) ----
n = 128
span = 3.0
g = np.linspace(-span, span, n)
GX, GY = np.meshgrid(g, g, indexing="xy")
P = np.stack([GX.ravel(), GY.ravel(), np.zeros(n * n)], 1)
Nrm = np.tile([0.0, 0.0, 1.0], (n * n, 1))
M = n * n

# ---- シーン (21/24/26/30 と同じ) ----
LIGHT = np.array([0.0, 0.0, 3.0]); I_L = 100.0
C_S = np.array([0.0, 0.0, 1.5]); A_S = 0.2
HC, RC, RHO, E_DC = 4.0, 3.0, 0.8, 100.0
LC = RHO * E_DC / np.pi
AC = np.pi * RC ** 2
N_S = 64


def ray_sphere(P, D, r, C=C_S, a=A_S, eps=1e-6):
    """ray O=P, 単位方向 D, 最大距離 r が球 (C,a) に当たるか。broadcast 可能。"""
    oc = P - C
    b = (oc * D).sum(-1)
    c = (oc * oc).sum(-1) - a * a
    disc = b * b - c
    sq = np.sqrt(np.maximum(disc, 0.0))
    t_near = -b - sq
    return (disc >= 0) & (t_near > eps) & (t_near < r - eps)


# ---- 直接光 (点光源 + 球 shadow ray) ----
dL = LIGHT[None, :] - P
rL = np.linalg.norm(dL, axis=1)
dirL = dL / rL[:, None]
vis_dir = ~ray_sphere(P, dirL, rL)
cos_r = (dirL * Nrm).sum(1)
E_dir = I_L * np.maximum(cos_r, 0.0) / rL ** 2 * vis_dir

# ---- GI 1 バウンス MC (天井円盤 + バウンス shadow ray), ピクセル chunk ----
E_gi = np.zeros(M)
for s in range(0, M, 4096):
    sl = slice(s, s + 4096)
    Pc = P[sl]
    Mc = Pc.shape[0]
    u = rng.random((Mc, N_S)); v = rng.random((Mc, N_S))
    rho = RC * np.sqrt(u); th = 2 * np.pi * v
    Q = np.stack([rho * np.cos(th), rho * np.sin(th), np.full_like(rho, HC)], -1)
    Pex = np.broadcast_to(Pc[:, None, :], (Mc, N_S, 3))
    pq = Q - Pex
    rq = np.linalg.norm(pq, axis=-1)
    dq = pq / rq[..., None]
    cos_b = HC / rq
    G = LC * cos_b * cos_b / rq ** 2
    Vb = ~ray_sphere(Pex, dq, rq)
    E_gi[sl] = AC * (G * Vb).mean(1)

E_total = E_dir + E_gi


def tonemap(E, scale):
    return np.clip(np.clip(E * scale, 0, 1) ** (1 / 2.2), 0, 1)


pos = E_total[E_total > 1e-9]
p99 = np.percentile(pos, 99) if pos.size else 1.0
scale = 0.8 / (p99 + 1e-9)

img_dir = np.repeat(tonemap(E_dir, scale).reshape(n, n)[..., None], 3, -1)
img_both = np.repeat(tonemap(E_total, scale).reshape(n, n)[..., None], 3, -1)
div = np.ones((n, 4, 3))
canvas = np.concatenate([img_dir, div, img_both], axis=1)
rgb = (np.clip(canvas, 0, 1) * 255 + 0.5).astype(np.uint8)

# ---- 診断 lux (影中心と影外 x≈0.6, 26/30 と同じ受点) ----
ix = iy = int(np.argmin(np.abs(g)))
jc = int(np.argmin(np.abs(g - 0.6)))
ci = iy * n + ix
co = iy * n + jc
print("### 34 MC GI 統合レンダラ: 左=直接のみ / 右=直接+天井 1 バウンス GI")
print()
print(f"床 {n}x{n} ({M} px), 天井 MC N={N_S}/px, seed=0, ρ={RHO}, E_dc={E_DC:.0f}, F_c={RC**2/(RC**2+HC**2):.3f}")
print(f"共通露出: p99(E_total)={p99:.2f} lux, scale={scale:.4f}")
print()
print("| 受点 | E_dir [lux] | E_gi [lux] | E_total [lux] |")
print("|---|---|---|---|")
print(f"| 影中心 ({g[ix]:+.2f},{g[iy]:+.2f}) | {E_dir[ci]:.2e} | {E_gi[ci]:.2f} | {E_total[ci]:.2f} |")
print(f"| 影外 x={g[jc]:+.2f} | {E_dir[co]:.2f} | {E_gi[co]:.2f} | {E_total[co]:.2f} |")
print(f"| 床平均 | {E_dir.mean():.2f} | {E_gi.mean():.2f} | {E_total.mean():.2f} |")
print()
print(f"max E_dir={E_dir.max():.1f}, max E_gi={E_gi.max():.1f} lux、"
      f"GI>10 lux のピクセル割合 {(E_gi > 10).mean():.1%}。")
print("左パネルは影中心が真っ黒 (直接 0)、右パネルは天井バウンスで持ち上がり、"
      "球のバウンス遮蔽で影位置がわずかに暗い円として残る。")
print()

# ---- PNG 出力 (標準ライブラリ zlib/struct, 生成物) ----
def png_chunk(typ, data):
    c = typ + data
    return (struct.pack(">I", len(data)) + c
            + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF))


h, w, _ = rgb.shape
raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
png_bytes = (b"\x89PNG\r\n\x1a\n"
             + png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
             + png_chunk(b"IDAT", zlib.compress(raw, 9))
             + png_chunk(b"IEND", b""))
HERE = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(HERE, "gi_compare.png")
with open(out, "wb") as f:
    f.write(png_bytes)
print(f"wrote {out} {w}x{h} {os.path.getsize(out)} bytes")
print()

# ---- 物理 assert (30/26/32 の数値域) ----
assert E_dir[ci] < 1e-6, "影中心の直接光は 0 (21/26/30 のアンブラ)"
assert E_gi[ci] > 15.0, f"影中心が GI で持ち上がる (30 の遮蔽込み ~27 lux): {E_gi[ci]:.1f}"
assert E_gi[ci] < 32.0, "影中心 GI は遮蔽なし天井 fill 28.8 前後以下 (バウンス遮蔽 + MC)"
assert E_total[ci] > 15.0, "GI で影が真っ黒でなくなる"
assert E_dir[co] > 5.0, f"影の外は直接光が点灯 (26 の 10.4 lux): {E_dir[co]:.1f}"
assert E_gi.mean() > 5.0, "天井バウンス GI が床全体に乗る"
assert np.isfinite(E_total).all() and (E_total >= 0).all(), "照度は有限・非負"
assert os.path.getsize(out) > 1000, "比較 PNG が書けている"
print("assert: すべて通過")
