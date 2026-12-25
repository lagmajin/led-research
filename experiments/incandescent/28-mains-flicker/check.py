# ============================================================
# 28-mains-flicker: 商用 AC・位相制御調光の温度リップルとちらつき指標
#
#   22/23 の小信号・理想 PWM では扱わなかった実駆動波形を、全非線形 T^4 熱モデル
#   C dT/dt = P_in(t) - k T^4 (k=P0/T0^4, τ=C T0/(4P0)) で積分し、定常周期状態の
#   温度・光束リップルと flicker index を出す (分類 B/E)。
#
#   問い:
#   1. 抵抗負荷の白熱灯は通常の商用 AC (50Hz) でも P(t)=2P0 sin²(ωt)=P0(1-cos2ωt)
#      の 100Hz 電力リップル (0..2P0, 平均 P0) を受ける。熱時定数 τ で平滑化され、
#      100Hz の温度・光束ちらつきは実際どの程度か (22 は小信号 δP=P0 の線形見積もりで、
#      大振幅・非正弦の絶対値は非線形積分が要ると残した)。τ=0.05/0.1/0.2 s で比較。
#   2. 位相制御 (leading-edge ダイマー): 各半波 (100Hz, 位相 u∈[0,π]) で点弧角 α
#      まで OFF、α→π を導通 P=2P0 sin²u。α=0 が全導通 (=商用 AC)、α=π/2 で平均 50%、
#      α=3π/4 で ~9%。平均電力・平均光束・flicker index を α=0,π/4,π/2,3π/4 で比べる。
#
#   光束 proxy は m=(T/T0)^4 (全放射 T^4、23 と同じ)。可視光束は 01/06 の K_rad 温度
#   依存でこれより急に変わるので、m のリップルは保守的な下限側。色 (黒体軌跡) は
#   温度に依存するがここでは温度・光束の時間変化にとどめる。numpy のみ・乱数なし。
# ============================================================
import numpy as np

P0, T0, F_LINE = 60.0, 2800.0, 50.0
K_RAD = P0 / T0 ** 4
W_LINE = 2 * np.pi * F_LINE          # 商用 50Hz の角周波数; 電力リップルは 2F_LINE=100Hz
DT, T_END, MEAS_START = 1e-4, 2.0, 1.9   # 2 s 積分 (τ=.1 の 20τ), 最後 0.1s=10 半波を測定


def thermal_constants(tau):
    C = 4.0 * P0 * tau / T0
    return C


def rk4(T, t, dt, pin, C):
    f = lambda TT, tt: (pin(tt) - K_RAD * TT ** 4) / C
    k1 = f(T, t)
    k2 = f(T + .5 * dt * k1, t + .5 * dt)
    k3 = f(T + .5 * dt * k2, t + .5 * dt)
    k4 = f(T + dt * k3, t + dt)
    return T + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def u_rect(t):
    """整流後の半波位相 [0,π]: |sin(ωt)| の位相。"""
    return (W_LINE * t) % np.pi


def pin_mains(t):
    """商用 AC 抵抗負荷の瞬時電力 = 全波整流と同じ 2P0 sin²u = P0(1-cos2ωt), 平均 P0。"""
    u = u_rect(t)
    return 2.0 * P0 * np.sin(u) ** 2


def make_phase_pin(alpha):
    """位相制御: 半波位相 u>=alpha で導通 2P0 sin²u、それ以外は 0。alpha=0 で全導通。"""
    a = float(alpha)

    def pin(t):
        u = u_rect(t)
        cond = u >= a
        return np.where(cond, 2.0 * P0 * np.sin(u) ** 2, 0.0)
    return pin


def integrate(pin, tau):
    C = thermal_constants(tau)
    n = int(round(T_END / DT))
    T = T0
    ts, Ts, Ps = [], [], []
    for i in range(n):
        t = i * DT
        T = rk4(T, t, DT, pin, C)
        if t >= MEAS_START:
            ts.append(t + DT)
            Ts.append(T)
            Ps.append(pin(t + DT))
    return np.array(ts), np.array(Ts), np.array(Ps)


def flicker_metrics(t, T, P):
    m = (T / T0) ** 4
    Tmean, Tpp = T.mean(), T.max() - T.min()
    mmean, mpp = m.mean(), m.max() - m.min()
    depth = mpp / mmean                       # 相対 pp リップル
    above = np.maximum(m - mmean, 0.0)
    tot = np.trapezoid(m, t) if hasattr(np, "trapezoid") else np.trapz(m, t)
    fi = (np.trapezoid(above, t) if hasattr(np, "trapezoid") else np.trapz(above, t)) / tot
    return dict(Pmean=P.mean(), Tmean=Tmean, Tpp=Tpp, mmean=mmean, mpp=mpp,
                depth=depth, FI=fi)


def analytic_pmean_ratio(alpha):
    """平均電力/P0 = (2/π)∫_α^π sin²u du = 1 - α/π + sin(2α)/(2π)。"""
    a = float(alpha)
    return 1.0 - a / np.pi + np.sin(2 * a) / (2 * np.pi)


print("### 1. 商用 AC (50Hz, 電力リップル 100Hz, 平均 P0=60W) の温度・光束ちらつき")
print()
print("P(t)=P0(1-cos 2ωt), τ はフィラメント熱時定数 (01/06/22 の桁 0.05-0.2 s)。")
print()
print("| τ [s] | 平均 T [K] | T pp [K] | 平均光束 m=(T/T0)^4 | 光束 pp | 相対リップル | Flicker Index |")
print("|---|---|---|---|---|---|---|")
mains = {}
for tau in (0.05, 0.1, 0.2):
    t, T, P = integrate(pin_mains, tau)
    r = flicker_metrics(t, T, P)
    mains[tau] = r
    print(f"| {tau:.2f} | {r['Tmean']:.1f} | {r['Tpp']:.2f} | {r['mmean']:.4f} | "
          f"{r['mpp']:.4f} | {r['depth']:.2%} | {r['FI']:.4f} |")
print()
r10 = mains[0.1]
print(f"τ=0.1s でも 100Hz は熱慣性で平滑化: T pp {r10['Tpp']:.1f} K、光束相対 pp {r10['depth']:.2%}、"
      f"FI {r10['FI']:.3f}。22 の 0.5Hz 変調 (pp 134 K) よりはるかに小さく、商用周波ちらつきは"
      "白熱灯では目立ちにくい (ただし τ が小さい小型ランプ・位相制御では増える)。")
print()

assert 2750 < r10['Tmean'] < 2820, "全導通・平均電力 P0 で平均 T は T0 付近"
assert r10['Tpp'] < 40.0, "100Hz リップルは τ=.1s で小さい (22 の線形見積もり ~22K pp と同桁)"
assert r10['depth'] < 0.06, "光束ちらつきは数%未満"
assert mains[0.2]['Tpp'] < mains[0.1]['Tpp'] < mains[0.05]['Tpp'], "τ が大きいほどリップルは平滑化"
assert 0.0 <= r10['FI'] < 0.2, "flicker index は小さい"
print("assert (1): すべて通過")
print()

# ============================================================
# 2. 位相制御 (leading-edge ダイマー), τ=.1s, 50Hz
# ============================================================
print("### 2. 位相制御調光 (点弧角 α, leading-edge), τ=0.1 s, 50Hz")
print()
print("| α | 導通 | 平均 P 解析/P0 | 平均 P 積分/P0 | 平均光束 m | 平均 T [K] | T pp [K] | 相対リップル | FI |")
print("|---|---|---|---|---|---|---|---|---|")
alphas = [(0.0, "全導通"), (np.pi / 4, "π/4"), (np.pi / 2, "π/2"), (3 * np.pi / 4, "3π/4")]
phase_rows = []
prev_m = np.inf
for alpha, lab in alphas:
    pin = make_phase_pin(alpha)
    t, T, P = integrate(pin, 0.1)
    r = flicker_metrics(t, T, P)
    p_an = analytic_pmean_ratio(alpha)
    p_int = r['Pmean'] / P0
    phase_rows.append((alpha, lab, p_an, p_int, r))
    print(f"| {lab} | {np.degrees(alpha):.0f}° | {p_an:.3f} | {p_int:.3f} | {r['mmean']:.3f} | "
          f"{r['Tmean']:.0f} | {r['Tpp']:.1f} | {r['depth']:.2%} | {r['FI']:.3f} |")
print()
m_means = [row[4]['mmean'] for row in phase_rows]
p_ints = [row[3] for row in phase_rows]
print("点弧角を遅らせると導通時間が減り平均電力・平均光束 (調光レベル) が単調に下がる。"
      f"α=π/2 で平均 ~{phase_rows[2][3]:.0%} 電力・光束 {phase_rows[2][4]['mmean']:.2f}、"
      f"α=3π/4 で ~{phase_rows[3][3]:.0%} 電力まで暗くなる。FI・相対リップルは深い調光と"
      "長い OFF 区間で変化するが、100Hz 周期と熱時定数のフィルタ下での実数値を表に出した (E)。")
print()

for alpha, lab, p_an, p_int, r in phase_rows:
    assert abs(p_int - p_an) < 0.03, f"α={lab}: 積分平均電力 {p_int:.3f} は解析 {p_an:.3f} に一致"
for i in range(1, len(m_means)):
    assert m_means[i] < m_means[i - 1], "点弧角が大きいほど平均光束は単調減少"
for i in range(1, len(p_ints)):
    assert p_ints[i] < p_ints[i - 1] + 1e-9, "平均電力は単調減少"
assert abs(phase_rows[0][4]['mmean'] - 1.0) < 0.02, "α=0 は全導通 (=Part1 τ=.1)"
print("assert (2): すべて通過")
print()
print("assert: すべて通過")
