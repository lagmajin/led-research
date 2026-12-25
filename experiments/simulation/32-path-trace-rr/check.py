# ============================================================
# 32-path-trace-rr: 複数バウンス MC とロシアンルーレット (25 のパストレーシング検証)
#
#   25 は閉じた F=1 の 2 面 (床 f・天井 c) でラジオシティ幾何級数
#       E_tot = E_d/(1-q),  q = ρ_f ρ_c
#   を決定論 (部分和・反復・2x2 求解) で出した。ここでは MC/パストレーシングで
#   複数バウンスを扱うときの 2 つの物理的に正しい振る舞いを確かめる。
#
#   問い (分類 A 恒等 + C 期待値 + B/E 近似・トレードオフ):
#   1. 有限 K バウンスで打ち切るパストレーサは部分和 S_K=E_d(1-q^(K+1))/(1-q)
#      に落ち、無限解 E_inf に対し tail = E_d q^(K+1)/(1-q) の低バイアス
#      (打ち切り誤差) を系統的に持つか。K→∞ で 0 になるか。
#   2. ロシアンルーレット (RR): 各レベルで確率 p で次へ進み (1-p で終了)、
#      生存者の RR 重みを W←W/p と補償すると、1 パスの期待スコアが
#          E[score] = Σ_k E[到達 k] W_k c_k = Σ_k p^k p^{-k} E_d q^k = E_inf
#      となり、打ち切りバイアスが消える (不偏, A/C)。RMSE は ~1/√N。
#   3. 物理的なスループット/アルベド比例の生存 p=q (1 往復 ρ_fρ_c) では
#      W_k q^k = q^{-k} q^k = 1 で各訪問レベルの寄与が E_d 一定、平均パス長
#      E[n]=1/(1-p)=1/(1-q)=2.78 の粒子ランダムウォークになる。固定 p の
#      終了確率を .5/q/.9 と振ると、平均はどれも不偏だが分散とパス長が
#      トレードオフ (p<q で重み (q/p)^k が成長、分散発散条件 p>q²)。
#
#   理想化: 25 と同じ F=1 無限平行 2 面・一様 E_d=100・灰色 ρ_f=ρ_c=.8。
#   F=1 では cosine/面光源サンプルの期待値は視野率 1 で決定論と同じ (24/25) なので、
#   ここでの MC の乱数は RR の生存/終了だけ。遮蔽 V は 30 が 1 バウンスで検証済み。
#   乱数 seed 固定, numpy のみ。
# ============================================================
import numpy as np

np.random.seed(42)

E_D = 100.0
RF = RC = 0.8
Q = RF * RC                 # 0.64, 1 往復 (床 ρ_f・天井 ρ_c) の輸送率


# ---- 25 の決定論基準 (部分和・閉形式・反復・2x2 求解) ----
def e_inf():
    return E_D / (1.0 - Q)


def partial_sum(K):
    return E_D * (1.0 - Q ** (K + 1)) / (1.0 - Q)


def tail_bias(K):
    """無限解 - 有限 K 部分和 = E_d q^(K+1)/(1-q) (打ち切りで失う tail)。"""
    return E_D * Q ** (K + 1) / (1.0 - Q)


def iterative_bounces(tol=1e-14, max_k=4000):
    E = E_D
    term = E_D
    k = 0
    for k in range(1, max_k + 1):
        term *= Q
        E += term
        if abs(term) < tol * E_D:
            break
    return E, k


def radiosity_solve():
    A = np.array([[1.0, -RF], [-RC, 1.0]])
    b = np.array([RF * E_D, 0.0])
    Mf, Mc = np.linalg.solve(A, b)
    return Mf, Mc


E_INF = e_inf()
MF, MC = radiosity_solve()
E_ITER, K_CONV = iterative_bounces()

# ============================================================
# 1. 決定論基準と有限バウンス打ち切りバイアス
# ============================================================
print("### 1. 閉空間ラジオシティ基準 (25) と最大 K バウンス打ち切りの低バイアス")
print()
print(f"ρ_f=ρ_c=.8, q=ρ_fρ_c={Q:.2f}, E_d={E_D:.0f} lux。"
      f"E_inf=E_d/(1-q)={E_INF:.2f} lux (倍率 {1/(1-Q):.4f})。")
print(f"2x2 求解 M_f={MF:.2f}, M_c={MC:.2f}, E_d+M_c={E_D+MC:.2f}、"
      f"反復収束 k={K_CONV} で {E_ITER:.2f}。")
print()
print("| K (天井返り) | 部分和 S_K [lux] | 打ち切りバイアス E_inf-S_K [lux] | 相対バイアス |")
print("|---|---|---|---|")
for K in [0, 1, 2, 3, 5, 10]:
    s = partial_sum(K)
    bias = E_INF - s
    rel = bias / E_INF
    print(f"| {K} | {s:8.2f} | {bias:8.2f} | {rel:6.2%} |")
print(f"| ∞ | {E_INF:8.2f} | 0.00 | 0.00% |")
print()
print("有限 K で打ち切るパストレーサは S_K までしか返さず、無限解に対し tail "
      "E_d q^(K+1)/(1-q) だけ系統的に低い。K=3 でも "
      f"{(E_INF-partial_sum(3))/E_INF:.0%} 低く、K=10 でようやく "
      f"{tail_bias(10)/E_INF:.2%} まで縮む (q=.64 の収束の遅い部屋)。")
print()

assert abs(E_ITER - E_INF) / E_INF < 1e-9, "反復は無限級数に一致 (25)"
assert abs((E_D + MC) - E_INF) / E_INF < 1e-9, "2x2 求解も E_inf に一致 (25)"
for K in [0, 1, 2, 3, 5, 10]:
    assert abs((E_INF - partial_sum(K)) - tail_bias(K)) < 1e-9, "tail は E_d q^(K+1)/(1-q)"
    assert partial_sum(K) < E_INF, "有限 K 部分和は無限解より小さい (低バイアス)"
assert tail_bias(3) / E_INF > 0.15, "K=3 打ち切りは 15% 超の系統的低バイアス"
assert tail_bias(10) / E_INF < 0.01, "K=10 でもまだ 1% 弱の tail"
print("assert (1): すべて通過")
print()


# ============================================================
# 2. ロシアンルーレット MC: 打ち切りなしの不偏推定 (p=q, アルベド/スループット比例)
# ============================================================
def rr_path(rng, p):
    """1 本の RR パス。レベル k の寄与 W E_d q^k を加え、確率 p で生存・W/=p 補償。
    p=q では W q^k=1 で各レベル E_d 一定。スコアと訪問レベル数 n を返す。"""
    W = 1.0
    k = 0
    score = 0.0
    n = 0
    while True:
        score += W * E_D * (Q ** k)
        n += 1
        if rng.random() < p:
            W /= p
            k += 1
        else:
            break
    return score, n


def run_trials(N, T, p, rng):
    means, lens = [], []
    for _ in range(T):
        tot_s = 0.0
        tot_n = 0
        for _ in range(N):
            s, n = rr_path(rng, p)
            tot_s += s
            tot_n += n
        means.append(tot_s / N)
        lens.append(tot_n / N)
    return np.array(means), np.array(lens)


P_PHYS = Q
print("### 2. ロシアンルーレット MC (p=q=.64, スループット/アルベド比例生存)")
print()
print("E[score]=E_inf の不偏推定。p=q では重みが成長せず (W q^k=1)、"
      "平均パス長 1/(1-q)=2.78 のランダムウォーク。")
print()
print("| N/試行 | 試行 | MC 平均 [lux] | 試行間 RMSE | 平均パス長 |")
print("|---|---|---|---|---|")
Ns = [64, 256, 1024, 4096]
Nt = {64: 100, 256: 80, 1024: 40, 4096: 20}
rng = np.random.default_rng(42)
rmse_by_N = {}
mu_final = len_final = None
for N in Ns:
    means, lens = run_trials(N, Nt[N], P_PHYS, rng)
    mu = means.mean()
    rmse = np.sqrt(((means - E_INF) ** 2).mean())
    rmse_by_N[N] = rmse
    mu_final, len_final = mu, lens.mean()
    print(f"| {N} | {Nt[N]} | {mu:7.2f} | {rmse:6.3f} | {lens.mean():5.2f} |")
print()
slope = np.polyfit(np.log(Ns), np.log([rmse_by_N[n] for n in Ns]), 1)[0]
ratio = rmse_by_N[64] / max(rmse_by_N[4096], 1e-12)
print(f"N=4096×20 の平均 {mu_final:.2f} vs E_inf {E_INF:.2f} lux (不偏)。"
      f"平均パス長 {len_final:.2f} (解析 1/(1-q)={1/(1-Q):.2f})。")
print(f"RMSE 比 64/4096={ratio:.1f}、log-slope={slope:.2f} (~-0.5)。"
      f"RR は期待値として無限級数を回復し、K=3 打ち切り {partial_sum(3):.0f} lux の"
      "系統的低バイアス (tail 46.6) を消す。")
print()

assert abs(mu_final - E_INF) / E_INF < 0.05, "RR MC 平均は E_inf に不偏"
assert -0.85 < slope < -0.2, f"RMSE は ~N^-0.5 (slope {slope:.2f})"
assert ratio > 3.0, "RMSE は N とともに減少 (1/√N)"
assert abs(len_final - 1 / (1 - Q)) / (1 / (1 - Q)) < 0.2, "平均パス長は 1/(1-q)"
assert mu_final > partial_sum(3) + 30.0, "RR は K=3 打ち切りが失う tail を期待値で回復"
print("assert (2): すべて通過")
print()

# ============================================================
# 3. RR 終了確率 p の分散・パス長トレードオフ
# ============================================================
print("### 3. RR 終了確率 p と分散・パス長 (N=2048×8 試行)")
print()
print("| p | 解析 平均長 1/(1-p) | MC 平均長 | MC 平均 [lux] | 試行 SD | 重み W q^k の挙動 |")
print("|---|---|---|---|---|---|")
p_rows = []
for p, note_w in [(0.5, "成長 (q/p=1.28>1, 高分散)"),
                 (Q, "一定 (q/p=1, スループット比例)"),
                 (0.9, "減衰 (q/p=.71<1, 低分散・長パス)")]:
    means, lens = run_trials(2048, 8, p, rng)
    mu = means.mean()
    sd = means.std(ddof=1)
    len_an = 1 / (1 - p)
    len_mc = lens.mean()
    p_rows.append((p, len_an, len_mc, mu, sd))
    print(f"| {p:.2f} | {len_an:5.2f} | {len_mc:5.2f} | {mu:7.2f} | {sd:6.2f} | {note_w} |")
print()
print("どの固定 p でも E[score]=E_inf で平均は不偏。p<q では RR 重み (q/p)^k が成長し、"
      "分散発散の条件は q²/p<1 → p>q²=.4096 (p=.5 はこの直上で分散大)。p=q は重み成長なく"
      "パスも短く、実際のパストレーサのアルベド/スループット比例 RR に相当する。"
      "p=.9 は分散を抑えるがパスが平均 10 と長くコスト増。")
print()

for p, len_an, len_mc, mu, sd in p_rows:
    assert abs(mu - E_INF) / E_INF < 0.10, f"p={p}: RR 平均は不偏"
    assert abs(len_mc - len_an) / len_an < 0.15, f"p={p}: 平均パス長は 1/(1-p)"
lens_an = [r[1] for r in p_rows]
assert lens_an[0] < lens_an[1] < lens_an[2], "終了確率 p が大きいほどパスは長い (1/(1-p))"
assert Q ** 2 < 0.5, "q²=.4096 < .5 で p=.5 は分散収束域 (ただし q より下で高分散)"
print("assert (3): すべて通過")
print()
print("assert: すべて通過")
