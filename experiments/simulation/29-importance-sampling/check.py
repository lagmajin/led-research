# ============================================================
# 29-importance-sampling: 重要度サンプリングによる MC 分散低減 (理想サンプラ)
#
#   27 の一様面積 MC は同軸円盤でもノイズ (RMSE ~1/√N) が残った。面光源への
#   直接光積分 E=∫ G dA, G=L h²/(ρ²+h²)² を極座標 dA=ρ dρ dθ で見ると、寄与密度
#   Gρ = L h² ρ/(ρ²+h²)² は ρ=0 付近に集中し、一様面積 pdf=1/A はこれと形がずれる。
#
#   問い (分類 A 恒等 + C/E 期待値・分散):
#   1. 寄与密度 Gρ に比例する pdf を解析的に作り、その逆関数で ρ をサンプルすると
#      MC 重み (Gρ)/q が定数 π L F = E_exact になり、分散が 0 (浮動小数点誤差級) に
#      なるか。F=R²/(R²+h²) は 24/27 と同じ同軸円盤の視野率。
#   2. 同じ N・試行数で一様面積サンプリング (27) と重要度サンプリングを比べ、平均は
#      両方とも E_exact=ρE_dF=40 lux に不偏で、重要度の SD/RMSE が桁違いに小さいか。
#
#   重要 pdf の導出 (θ 一様, ρ 周辺 pdf):
#     p(ρ) = 2 h² ρ/[F (ρ²+h²)²],  CDF ξ = ρ²/[F(ρ²+h²)]
#     → ρ = h sqrt(ξ F/(1-ξ F)),  ξ∈[0,1)
#     結合 pdf q(ρ,θ) = h² ρ/[π F (ρ²+h²)²]
#   このとき (Gρ)/q = π L F で一定。遮蔽 V や BRDF・GI 項があると完全一致は崩れ、
#   残った分散が NEE / 複数重要度サンプリング / パストレーシングの動機になる (注記)。
#
#   前提: 遮蔽なし V=1、完全拡散・一様輝度 L_b=ρE_d/π、R=h=1 m (F=.5, E=40 lux)。
#   乱数 seed 固定・numpy のみ。
# ============================================================
import numpy as np

np.random.seed(42)

E_D, RHO = 100.0, 0.8
L_B = RHO * E_D / np.pi
R = H = 1.0
F = R ** 2 / (R ** 2 + H ** 2)
E_EXACT = np.pi * L_B * F          # = ρ E_d F = 80*0.5 = 40 lux
N, TRIALS = 1024, 30


def geometry_G(rho):
    return L_B * H ** 2 / (rho ** 2 + H ** 2) ** 2


def sample_uniform(n):
    """一様面積: ρ=R√u, θ=2πv。極座標の結合 pdf q=ρ/(πR²)。"""
    u = np.random.rand(n)
    v = np.random.rand(n)
    rho = R * np.sqrt(u)
    th = 2 * np.pi * v
    q = rho / (np.pi * R ** 2)
    return rho, th, q


def sample_importance(n):
    """寄与密度 Gρ に比例: ρ=h√(ξF/(1-ξF)), θ 一様。結合 pdf q=h²ρ/[πF(ρ²+h²)²]。"""
    xi = np.clip(np.random.rand(n), 1e-12, 1.0 - 1e-12)
    v = np.random.rand(n)
    rho = H * np.sqrt(xi * F / (1.0 - xi * F))
    th = 2 * np.pi * v
    q = H ** 2 * rho / (np.pi * F * (rho ** 2 + H ** 2) ** 2)
    return rho, th, q


def polar_weight(rho, q):
    """極座標 MC 被積分関数は Gρ (dA=ρ dρ dθ); 重み (Gρ)/q。"""
    return geometry_G(rho) * rho / q


def trial_estimates(sampler, n, trials):
    ests, spread = [], []
    for _ in range(trials):
        rho, th, q = sampler(n)
        w = polar_weight(rho, q)
        ests.append(w.mean())
        spread.append(w.max() - w.min())
    return np.array(ests), np.array(spread)


print("### 1. 重要度サンプリングの理想重み (遮蔽なし同軸円盤)")
print()
print(f"R=h=1 m, F={F:.3f}, L_b=ρE_d/π={L_B:.3f}, 解析 E=πLF=ρE_dF={E_EXACT:.2f} lux")
rho_t = np.array([0.1, 0.3, 0.7, 1.0])
_, _, q_t = sample_importance(4)
# 任意の ρ で重みが一定 πLF になるか (pdf 式から直接)
G_t = geometry_G(rho_t)
q_direct = H ** 2 * rho_t / (np.pi * F * (rho_t ** 2 + H ** 2) ** 2)
w_t = G_t * rho_t / q_direct
print("| ρ [m] | MC 重み (Gρ)/q_i [lux] |")
print("|---|---|")
for r_, w_ in zip(rho_t, w_t):
    print(f"| {r_:.2f} | {w_:.6f} |")
print()
print(f"重みの最大-最小 = {w_t.max()-w_t.min():.2e} (浮動小数点誤差級)。全サンプルが定数 E_exact を返す。")
print()

assert abs(E_EXACT - 40.0) < 1e-9
assert np.allclose(w_t, E_EXACT, rtol=1e-10), "重要 pdf は寄与密度に比例し重みが πLF=E_exact で一定"
assert (w_t.max() - w_t.min()) < 1e-8, "理想サンプラの分散は 0 (数値誤差のみ)"
print("assert (1): すべて通過")
print()

print("### 2. 一様面積 vs 重要度サンプリング (同 N・同試行, 不偏性と分散)")
print()
u_est, u_spread = trial_estimates(sample_uniform, N, TRIALS)
i_est, i_spread = trial_estimates(sample_importance, N, TRIALS)
u_mean, i_mean = u_est.mean(), i_est.mean()
u_sd, i_sd = u_est.std(ddof=1), i_est.std(ddof=1)
u_rmse = np.sqrt(((u_est - E_EXACT) ** 2).mean())
i_rmse = np.sqrt(((i_est - E_EXACT) ** 2).mean())
print(f"N={N}/試行 × {TRIALS} 試行、総サンプル {N*TRIALS}")
print()
print("| サンプラ | 平均 E [lux] | 試行間 SD | RMSE vs 40 | 1 試行内の重み幅 |")
print("|---|---|---|---|---|")
print(f"| 一様面積 (27) | {u_mean:7.3f} | {u_sd:6.3f} | {u_rmse:6.3f} | {u_spread.mean():8.2f} |")
print(f"| 重要度 (寄与密度) | {i_mean:7.3f} | {i_sd:8.2e} | {i_rmse:8.2e} | {i_spread.mean():8.2e} |")
print()
speedup = u_rmse / max(i_rmse, 1e-15)
print(f"両者とも平均は解析 {E_EXACT:.1f} lux に不偏 (一様 {u_mean:.2f}, 重要 {i_mean:.4f})。")
print(f"重要度は RMSE を ~{speedup:.1e} 倍削減し、重みはほぼ定数 (SD {i_sd:.1e})。")
print("pdf を積分形 Gρ に一致させるとノイズが消える理想限界。実際の GI・影 V・BRDF 項は")
print("完全には逆関数化できず、その残差分散が NEE・複数重要度サンプリング・パストレーシングの動機。")
print()

assert abs(u_mean - E_EXACT) / E_EXACT < 0.05, "一様 MC も不偏 (27 と同じ)"
assert abs(i_mean - E_EXACT) / E_EXACT < 1e-6, "重要度 MC も不偏"
assert i_rmse < 1e-6, "理想重要度サンプラの RMSE は数値誤差級"
assert i_rmse * 1e3 < u_rmse, "重要度の分散は一様より桁違いに小さい (>1000× 相当)"
assert i_sd < u_sd, "試行間 SD も重要度が小さい"
print("assert (2): すべて通過")
print()
print("assert: すべて通過")
