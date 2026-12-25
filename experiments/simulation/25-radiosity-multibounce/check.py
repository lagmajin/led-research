# ============================================================
# 25-radiosity-multibounce: 複数バウンス相互反射 (ラジオシティ) の幾何級数と収束
#
#   問い:
#   1. 24 の 1 バウンスを無限回に増やすと、閉じた白い部屋の相互反射はどう増幅するか。
#      床 f と天井 c の 2 面だけの閉空間 (視野率 F_fc=F_cf=1) で、床に直接照度 E_d
#      が当たるとき、ラジオシティ (放射発散度) M_f, M_c と床が受ける全照度 E_tot は
#      幾何級数 q=ρ_fρ_c で閉形式になるか (分類 A 恒等)。
#   2. 有限 K 回のバウンス部分和 E_d(1-q^{K+1})/(1-q) と反復バウンス計算、2x2 の
#      ラジオシティ線形求解が一致し、K→∞ で閉形式に収束するか (分類 A/B)。
#   3. 反射率 ρ が高いほど GI 増幅は大きく、暗い面 (ρ 小) では 1 に近いか。
#      1 バウンス (24) と無限バウンスの対応、開いた部屋 (F<1) への拡張を確認する。
#
#   理想化:
#   - 2 面は無限平行 (F=1)、完全拡散・一様反射率、一様な直接照度 E_d。24 の円盤 F は
#     開いた有限ジオメトリ (F_c=0.36 など) だったのに対し、ここは閉じた囲いの上限。
#   - スペクトル/色は ρ のスカラー (RGB は 24 の色滲み参照)。遮蔽・GI レイの交差は
#     F=1 では幾何学的に不要 (全放射が相手面へ届く)。乱数なし。
# ============================================================
import numpy as np

E_D = 100.0


def q_of(rf, rc):
    return rf * rc


def closed_factor(rf, rc):
    """無限バウンスの床全照度倍率 1/(1-ρ_fρ_c) と q。"""
    q = q_of(rf, rc)
    return q, 1.0 / (1.0 - q)


def partial_sum(E_d, rf, rc, K):
    """直接光 + K 回の天井返り (q^1..q^K) の部分和 E_d Σ_{j=0}^{K} q^j。"""
    q = q_of(rf, rc)
    return E_d * (1.0 - q ** (K + 1)) / (1.0 - q)


def iterative_bounces(E_d, rf, rc, tol=1e-14, max_k=4000):
    """q の幾何級数を 1 項ずつ加える反復。E_recv=E_d(1+q+q^2+...)。"""
    q = q_of(rf, rc)
    E_recv = E_d          # j=0: 直接光
    term = E_d            # 現在の項 q^j E_d
    k = 0
    for k in range(1, max_k + 1):
        term = term * q  # 次の天井返り q^k E_d (床ρ_f・天井ρ_c の 1 往復)
        E_recv = E_recv + term
        if abs(term) < tol * E_d:
            break
    return E_recv, k


def radiosity_solve(E_d, rf, rc):
    """2x2 ラジオシティ行列を直接解く。
    M_f = ρ_f(E_d + M_c)   床は直接 E_d と天井 M_c を受けて反射
    M_c = ρ_c M_f          天井は床 M_f だけを受けて反射 (直接光源なし)
    """
    A = np.array([[1.0, -rf],
                  [-rc, 1.0]])
    b = np.array([rf * E_d, 0.0])
    Mf, Mc = np.linalg.solve(A, b)
    return Mf, Mc


# ============================================================
# 1. 基準ケース ρ_f=ρ_c=0.8: 部分和・反復・閉形式・線形求解
# ============================================================
rf0 = rc0 = 0.8
q0, fac0 = closed_factor(rf0, rc0)
E_inf0 = E_D * fac0
Mf0, Mc0 = radiosity_solve(E_D, rf0, rc0)
E_solve0 = E_D + Mc0     # 床が受ける全照度 = 直接 + 天井からの放射発散度

print("### 1. 白い閉空間 ρ_f=ρ_c=0.8 (q=ρ_fρ_c={:.2f})".format(q0))
print()
print(f"直接照度 E_d={E_D:.0f} lux。無限バウンス倍率 1/(1-q)={fac0:.4f}、"
      f"E_tot={E_inf0:.2f} lux。")
print(f"2x2 ラジオシティ解: M_f={Mf0:.2f}, M_c={Mc0:.2f}、床受光 E_d+M_c={E_solve0:.2f} lux。")
print()
print("| K (天井返り回数) | 部分和 E_dΣq^j [lux] | 閉形式 E_d(1-q^(K+1))/(1-q) | 相対差 |")
print("|---|---|---|---|")
max_partial_err = 0.0
E_iter_prev = E_D
for K in [0, 1, 2, 3, 5, 10]:
    s_formula = partial_sum(E_D, rf0, rc0, K)
    # 反復を K 回まで進めた値 (独立に累積)
    q = q0
    s_iter = E_D
    term = E_D
    for k in range(1, K + 1):
        term = term * q
        s_iter += term
    rel = abs(s_iter - s_formula) / s_formula
    max_partial_err = max(max_partial_err, rel)
    print(f"| {K} | {s_iter:8.2f} | {s_formula:8.2f} | {rel:.1e} |")
E_iter_inf, k_conv = iterative_bounces(E_D, rf0, rc0)
print(f"| ∞ (収束 k={k_conv}) | {E_iter_inf:8.2f} | {E_inf0:8.2f} | "
      f"{abs(E_iter_inf-E_inf0)/E_inf0:.1e} |")
print()
print(f"1 バウンス (K=1) は {partial_sum(E_D,rf0,rc0,1):.1f} lux、"
      f"無限バウンスは {E_inf0:.1f} lux。24 の開いた円盤 F_c=0.36 の fill 28.8 lux は、"
      "閉じた F=1 囲いの最初の天井返り qE_d=64 lux より小さく、開いた部屋と閉じた部屋の間にある。")
print()

assert abs(E_iter_inf - E_inf0) / E_inf0 < 1e-9, "反復バウンスは無限級数の閉形式に収束"
assert abs(E_solve0 - E_inf0) / E_inf0 < 1e-9, "2x2 ラジオシティ求解は幾何級数と一致"
assert max_partial_err < 1e-12, "有限 K の部分和は E_d(1-q^(K+1))/(1-q) に一致"
assert partial_sum(E_D, rf0, rc0, 1) < E_inf0, "複数バウンスは 1 バウンスより明るい"
assert q0 < 1.0, "q=ρ_fρ_c<1 で収束"
print("assert (1): すべて通過")
print()

# ============================================================
# 2. 反射率による GI 増幅 (暗い面 ~ 白い閉空間)
# ============================================================
print("### 2. 反射率と GI 増幅 (E_d=100 lux, 無限バウンス)")
print()
print("| ρ_f | ρ_c | q=ρ_fρ_c | 倍率 1/(1-q) | E_tot [lux] | M_f [lux] |")
print("|---|---|---|---|---|---|")
pairs = [(0.3, 0.3), (0.5, 0.8), (0.8, 0.8), (0.9, 0.9)]
rows = []
for rf, rc in pairs:
    q, fac = closed_factor(rf, rc)
    E_inf = E_D * fac
    Mf, Mc = radiosity_solve(E_D, rf, rc)
    E_iter, _ = iterative_bounces(E_D, rf, rc)
    rows.append((rf, rc, q, fac, E_inf, Mf, E_iter))
    print(f"| {rf:.1f} | {rc:.1f} | {q:.2f} | {fac:6.3f} | {E_inf:7.1f} | {Mf:7.1f} |")
print()

facs = [r[3] for r in rows]
print(f"暗い ρ=.3 の部屋は倍率 {facs[0]:.2f} (GI わずか)、白い ρ=.9 の閉空間は "
      f"{facs[3]:.2f} 倍 (相互反射で {facs[3]:.1f}×)。ρ が上がるほど q→1 で収束は遅く、増幅は大きい。")
print()

for rf, rc, q, fac, E_inf, Mf, E_iter in rows:
    assert abs(E_iter - E_inf) / E_inf < 1e-8, f"ρ_f={rf},ρ_c={rc}: 反復=閉形式"
    assert q < 1.0
assert facs[0] < 1.15, "暗い面では GI 増幅は小さい"
assert facs[2] > 2.5, "白い面 ρ=.8 では 2.5 倍超の相互反射増幅"
assert facs[3] > facs[2] > facs[1] > facs[0], "GI 増幅は反射率とともに単調増加"
print("assert (2): すべて通過")
print()
print("assert: すべて通過")
