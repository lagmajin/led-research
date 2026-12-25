# ============================================================
# 27-monte-carlo-lighting: モンテカルロ面光源サンプリングとシャドウレイ
#
#   問い (AGENTS 分類 C 期待値 / E):
#   1. 面光源を一様面積サンプルし shadow ray を飛ばす MC 直接光
#        E_hat = (1/N) Σ [L cos_s cos_r V / r²] / p(x),  p=1/A
#      は、遮蔽なしなら解析視野率 (24 の同軸円盤 F=R²/(R²+h²), E=π L F) の
#      不偏推定になるか (平均の一致)。
#   2. 推定の分散は N とともに ~1/N、RMSE は ~1/√N で減るか (分散とコスト)。
#   3. 面光源サンプル + shadow ray で、点光源+球の硬い影 (21) と違い、
#      面光源では遮蔽率が 0/1 でなく部分的 (半影・ソフトシャドウ) になるか。
#
#   前提: 完全拡散円盤光源 (半径 R, 放射輝度 L)、受面は中心の法線が光源を向く。
#   一様面積サンプル ρ=R√u, θ=2πv (pdf=1/(πR²))。乱数は seed 固定。numpy のみ。
#   解析ターゲットは 24 と同じ E_d=100, ρ=.8 のバウンス円盤 L_b=ρE_d/π。
# ============================================================
import numpy as np

np.random.seed(42)

E_D, RHO = 100.0, 0.8
L_B = RHO * E_D / np.pi          # 25.4648 cd/m² (24 のバウンス輝度)


def sample_disk(N, R, H, L):
    """円盤光源 (中心 (0,0,H), 下向き法線) を一様面積サンプル。
    受点は原点・上向き法線。幾何項 G = L H²/(ρ²+H²)² と 面積 A=πR² を返す。"""
    u = np.random.rand(N)
    v = np.random.rand(N)
    rho = R * np.sqrt(u)
    th = 2 * np.pi * v
    x = rho * np.cos(th)
    y = rho * np.sin(th)
    r2 = rho ** 2 + H ** 2
    r = np.sqrt(r2)
    cos_s = H / r                 # 光源法線 (-z) と 光源→受点 方向
    cos_r = H / r                 # 受面法線 (+z) と 受点→光源 方向
    G = L * cos_s * cos_r / r2    # = L H²/(ρ²+H²)²
    A = np.pi * R ** 2
    X = np.stack([x, y, np.full(N, H)], axis=1)
    return X, G, A, r


def mc_estimate(G, A, V=None):
    """(A/N) Σ G V。V はシャドウ可視 (1=光が届く)。None は遮蔽なし。"""
    if V is None:
        return A * G.mean()
    return A * (G * V).mean()


def shadow_visibility(X, r, sphere_Cz, sphere_a, H):
    """受点 O=原点 から光源サンプル X への ray が球 (0,0,Cz), 半径 a に当たるか。
    当たれば V=0 (shadow)、外れれば V=1。21/24 の ray-sphere と同じ二次方程式。"""
    d = X / r[:, None]                 # 受点→光源 単位ベクトル
    C = np.array([0.0, 0.0, sphere_Cz])
    oc = -C                            # O - C, O=0
    b = (oc[None, :] * d).sum(1)        # oc・d (= -Cz d_z <0)
    c = (oc * oc).sum() - sphere_a ** 2
    disc = b * b - c
    sq = np.sqrt(np.maximum(disc, 0.0))
    t_near = -b - sq
    hit = (disc >= 0) & (t_near > 1e-6) & (t_near < r - 1e-6)
    return (~hit).astype(float)


# ============================================================
# 1. 不偏性と分散・コスト (遮蔽なし, R=H=1 → F=R²/(R²+H²)=0.5, E=ρE_d F=40)
# ============================================================
R1 = H1 = 1.0
F1 = R1 ** 2 / (R1 ** 2 + H1 ** 2)
E_exact = RHO * E_D * F1           # π L_b F = ρ E_d F = 80*0.5 = 40 lux

print("### 1. MC 面光源サンプリングの不偏性と分散 (遮蔽なし同軸円盤)")
print()
print(f"R={R1:.0f} m, H={H1:.0f} m, L_b=ρE_d/π={L_B:.3f} cd/m², "
      f"F={F1:.3f}, 解析 E=ρE_dF={E_exact:.2f} lux")
print()
print("| N/試行 | 試行数 | 総サンプル | 平均 E_hat [lux] | 試行間 SD | RMSE | RMSE√N (ほぼ一定) |")
print("|---|---|---|---|---|---|---|")
Ns = [16, 64, 256, 1024, 4096]
Nt = {16: 200, 64: 200, 256: 100, 1024: 50, 4096: 20}
rmse_by_N = {}
for N in Ns:
    ests = []
    for _ in range(Nt[N]):
        _, G, A, _ = sample_disk(N, R1, H1, L_B)
        ests.append(mc_estimate(G, A))
    ests = np.array(ests)
    mean = ests.mean()
    sd = ests.std(ddof=1)
    rmse = np.sqrt(((ests - E_exact) ** 2).mean())
    rmse_by_N[N] = rmse
    print(f"| {N} | {Nt[N]} | {N*Nt[N]} | {mean:7.3f} | {sd:6.3f} | {rmse:5.3f} | {rmse*np.sqrt(N):6.2f} |")
print()

bias_rel = abs(mean - E_exact) / E_exact
ratio_64_4096 = rmse_by_N[64] / rmse_by_N[4096]
slope = np.polyfit(np.log(Ns), np.log([rmse_by_N[n] for n in Ns]), 1)[0]
print(f"最大 N=4096 の平均 {mean:.2f} vs 解析 {E_exact:.2f} (相対誤差 {bias_rel:.2%})。")
print(f"RMSE 比 N=64 / N=4096 = {ratio_64_4096:.1f} (1/√N 則なら ~8)。RMSE の log-slope = {slope:.2f} (~ -0.5)。")
print("RMSE√N が N によらずほぼ一定で、誤差が 1/√N で減る MC のコスト則を示す。")
print()

assert bias_rel < 0.05, "N=4096, 複数試行で平均は解析 E に一致 (不偏)"
assert ratio_64_4096 > 3.0, "RMSE は N とともに減少 (1/√N 傾向)"
assert -0.8 < slope < -0.25, f"RMSE の N 依存は ~N^-0.5 (slope {slope:.2f})"
assert abs(E_exact - 40.0) < 1e-9, "解析ターゲットは 24 の ρE_dF=40 lux"
print("assert (1): すべて通過")
print()

# ============================================================
# 2. シャドウレイと面光源の半影 (21 の球を光源-受点間に)
# ============================================================
print("### 2. 面光源 MC + shadow ray: 球遮蔽で柔らかい影 (半影)")
print()
H2, R2 = 3.0, 1.0
Cz, a = 1.5, 0.25
N2, trials2 = 4096, 8
unoccl, occl, vfrac = [], [], []
for _ in range(trials2):
    X, G, A, r = sample_disk(N2, R2, H2, L_B)
    V = shadow_visibility(X, r, Cz, a, H2)
    unoccl.append(mc_estimate(G, A))
    occl.append(mc_estimate(G, A, V))
    vfrac.append(V.mean())
unoccl = np.array(unoccl); occl = np.array(occl); vfrac = np.array(vfrac)
E_un = unoccl.mean(); E_oc = occl.mean(); vf = vfrac.mean()
print(f"光源 円盤 R={R2:.1f} z={H2:.0f}, 球 (0,0,{Cz}) a={a}。N={N2}/試行 × {trials2}。")
print()
print("| 量 | 値 |")
print("|---|---|")
print(f"| 遮蔽なし MC E | {E_un:.2f} lux |")
print(f"| 球あり MC E (影) | {E_oc:.2f} lux |")
print(f"| 可視率 V の平均 (面光源の部分遮蔽) | {vf:.3f} |")
print()
print(f"球は光源円盤の中心側を部分的に隠し、shadow ray の {1-vf:.0%} が遮蔽 (V は 0/1 でも")
print(f"面積平均は中間 {vf:.2f})。点光源+球 (21) の硬い影が V=0/1 なのに対し、面光源では")
print("ペナンブラ (柔らかい影) になり、影の MC 照度が下がる。")
print()

assert E_oc < 0.95 * E_un, "遮蔽で影の MC 照度は下がる"
assert 0.05 < vf < 0.98, f"面光源の影は部分的 (半影), 可視率 {vf:.2f} が 0/1 でない"
assert np.isfinite(E_oc) and E_oc >= 0, "影の推定は有限・非負"
print("assert (2): すべて通過")
print()
print("assert: すべて通過")
