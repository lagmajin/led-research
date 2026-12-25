# ============================================================
# 22-thermal-dimming: 白熱灯の熱時定数と調光の温度リップル
#
#   問い:
#   1. 一定電力 P0 で T0 の平衡は保たれるか (非線形 T^4 モデル)。
#   2. 平衡まわりの線形化 dθ/dt + θ/τ = p(t)/C の過渡・正弦波応答は
#      解析解 (指数・振幅/位相) に一致するか (分類 A 恒等)。
#   3. 熱時定数 τ の低域通過: 電力リップルによる温度振幅は周波数でどう減るか。
#   4. 全非線形モデル T^4 で低周波変調と高周波変調を積分し、ちらつきと
#      PWM の関係を見る (分類 B/E)。高周波 PWM では T がほぼ一定で色度不変 (03)、
#      低周波/位相制御では T がリップルして明るさ (と黒体 T 経由で色) が揺らぐ。
#
#   前提・単位:
#   - 定格 P0=60 W, T0=2800 K (01/06 と同じ)。放射損失 kT^4 のみを陽にし、
#     k=P0/T0^4 [W/K^4]。伝導・対流・非一様コイルは τ と C に吸収する理想化。
#   - τ = C T0/(4P0) [s] を明示パラメータとし、基準 τ=0.1 s (一般照明の
#     フィラメントは 0.05-0.2 s 程度の桁)。C = 4P0 τ/T0 [J/K]。
#   - 数値積分は RK4。非線形は実時間 dt、線形化も同じ RK4。乱数なし。
# ============================================================
import numpy as np

P0 = 60.0
T0 = 2800.0
K_RAD = P0 / T0 ** 4
TAU = 0.1
C_TH = 4.0 * P0 * TAU / T0
D_P = 0.1 * P0          # 小信号変調振幅 δP = 0.1 P0


def deriv_nonlin(T, Pin):
    return (Pin - K_RAD * T ** 4) / C_TH


def deriv_lin(th, p, tau=TAU):
    return p / C_TH - th / tau


def rk4_nonlin(T, t, dt, pin_fn):
    f = lambda TT, tt: deriv_nonlin(TT, pin_fn(tt))
    k1 = f(T, t)
    k2 = f(T + 0.5 * dt * k1, t + 0.5 * dt)
    k3 = f(T + 0.5 * dt * k2, t + 0.5 * dt)
    k4 = f(T + dt * k3, t + dt)
    return T + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def rk4_lin(th, t, dt, p_fn, tau=TAU):
    f = lambda yy, tt: deriv_lin(yy, p_fn(tt), tau)
    k1 = f(th, t)
    k2 = f(th + 0.5 * dt * k1, t + 0.5 * dt)
    k3 = f(th + 0.5 * dt * k2, t + 0.5 * dt)
    k4 = f(th + dt * k3, t + dt)
    return th + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


print("### 1. 平衡 (非線形 T^4) と線形化モデルの解析解一致")
print()
print(f"P0={P0:.0f} W, T0={T0:.0f} K, k=P0/T0^4={K_RAD:.3e} W/K^4, "
      f"τ={TAU:.2f} s, C={C_TH:.4f} J/K")
print()

# 1a. 一定 P0 では T0 が平衡 (RK4 で derivative 0)
dt = 1e-3
T = T0
for i in range(1000):
    T = rk4_nonlin(T, i * dt, dt, lambda tt: P0)
eq_err = abs(T - T0)
print(f"一定 P0 を 1 s 積分: T={T:.6f} K (T0 との差 {eq_err:.2e} K)")

# 1b. 線形化ステップ応答: θ(t)=θ_ss(1-e^{-t/τ}), θ_ss=δP T0/(4P0)
dP_step = 0.1 * P0
theta_ss = dP_step * T0 / (4.0 * P0)
dt = 1e-3
th = 0.0
max_err_step = 0.0
n_step = int(0.5 / dt)   # 5τ
for i in range(n_step):
    t = i * dt
    th = rk4_lin(th, t, dt, lambda tt: dP_step)
    exact = theta_ss * (1.0 - np.exp(-(t + dt) / TAU))
    max_err_step = max(max_err_step, abs(th - exact))
print(f"ステップ δP=0.1P0: θ_ss={theta_ss:.2f} K, 5τ 後 θ={th:.3f} K "
      f"(解析 {theta_ss*(1-np.exp(-5)):.3f}), 最大誤差 {max_err_step:.2e} K")

# 1c. 線形化正弦波定常応答: θ=Amp sin(ωt-φ)
f_sin = 5.0
w = 2 * np.pi * f_sin
wT = w * TAU
Amp = (dP_step * T0 / (4.0 * P0)) / np.sqrt(1.0 + wT ** 2)
phi = np.arctan(wT)
th0 = Amp * np.sin(-phi)          # 定常解の初期位相 (過渡を消す)
period = 1.0 / f_sin
dt = period / 400.0
th = th0
max_err_sin = 0.0
n_per = 2
for i in range(int(n_per * period / dt)):
    t = i * dt
    th = rk4_lin(th, t, dt, lambda tt: dP_step * np.sin(w * tt))
    exact = Amp * np.sin(w * (t + dt) - phi)
    if (t + dt) > period:         # 過渡初期を除いた 2 周期目付近から比較
        max_err_sin = max(max_err_sin, abs(th - exact))
print(f"正弦波 {f_sin:.0f} Hz: ωτ={wT:.2f}, 振幅 Amp={Amp:.3f} K, 位相 φ={np.rad2deg(phi):.1f}°")
print(f"  数値積分 vs 解析 Amp sin(ωt-φ) の最大誤差 (2 周期目): {max_err_sin:.2e} K")
print()

assert eq_err < 1e-9, "一定 P0 で T0 は平衡 (非線形)"
assert max_err_step < 1e-4, "線形化ステップは指数解に一致"
assert max_err_sin < 1e-2, "線形化正弦波は振幅・位相の解析解に一致"
print("assert (1): すべて通過")
print()

# ============================================================
# 2. 周波数応答 (低域通過): ΔT(f) = 70 / sqrt(1+(2πfτ)^2)
# ============================================================
print("### 2. 温度リップルの周波数応答 (線形化, δP=0.1P0, τ=0.1 s)")
print()
GAIN_DC = D_P * T0 / (4.0 * P0)   # 70 K
print("| f [Hz] | ωτ | 温度振幅 ΔT [K] |")
print("|---|---|---|")
freqs = [0.5, 5.0, 50.0, 100.0, 1000.0, 5000.0]
amps = {}
for f in freqs:
    x = 2 * np.pi * f * TAU
    a = GAIN_DC / np.sqrt(1.0 + x * x)
    amps[f] = a
    print(f"| {f:g} | {x:8.2f} | {a:8.3f} |")
print()
fc = 1.0 / (2 * np.pi * TAU)
ratio_hf = amps[100.0] / amps[1000.0]
print(f"低周波準静的 ΔT(0.5 Hz)={amps[0.5]:.1f} K (DC ゲイン {GAIN_DC:.0f} K)。"
      f"高周波では ΔT∝1/f: ΔT(100)/ΔT(1000)={ratio_hf:.2f} (1/f 則なら 10.0)。")
print(f"低域通過のコーナー周波数 f_c=1/(2πτ)={fc:.2f} Hz。τ=0.05-0.2 s でも "
      "コーナーが動くだけで高周波リップルが小さい結論は変わらない。")
print()

assert 60.0 < amps[0.5] < 72.0, "低周波では準静的に DC ゲイン付近"
assert abs(ratio_hf - 10.0) / 10.0 < 0.05, "高周波 ωτ≫1 で ΔT∝1/f"
assert amps[5000.0] < 0.3, "5 kHz の PWM 級では温度リップルは無視できる"
print("assert (2): すべて通過")
print()

# ============================================================
# 3. 全非線形 T^4 モデル: 低周波 vs 高周波の変調
# ============================================================
print("### 3. 全非線形モデル (T^4) の温度リップル: 0.5 Hz vs 50 Hz, δP=0.1P0")
print()


def integrate_mod(f_mod, dt, t_end, measure_start):
    wm = 2 * np.pi * f_mod
    pin = lambda tt: P0 + D_P * np.sin(wm * tt)
    n = int(round(t_end / dt))
    T = T0
    rec = []
    for i in range(n):
        t = i * dt
        T = rk4_nonlin(T, t, dt, pin)
        if (i + 1) * dt >= measure_start:
            rec.append(T)
    rec = np.array(rec)
    return rec.max(), rec.min(), rec.mean()


# 低周波 0.5 Hz (周期 2 s): 3 周期積分、最後の 1 周期を測定
hi_l, lo_l, mean_l = integrate_mod(0.5, 1e-3, 6.0, 4.0)
pp_l = hi_l - lo_l
amp_l = pp_l / 2.0

# 高周波 50 Hz (周期 0.02 s): 0.6 s (30 周期) 積分、最後の 0.1 s (5 周期) を測定
hi_h, lo_h, mean_h = integrate_mod(50.0, 1e-4, 0.6, 0.5)
pp_h = hi_h - lo_h
amp_h = pp_h / 2.0

an_low = GAIN_DC / np.sqrt(1 + (2 * np.pi * 0.5 * TAU) ** 2)
an_high = GAIN_DC / np.sqrt(1 + (2 * np.pi * 50.0 * TAU) ** 2)

print("| 変調周波数 | 最高 T [K] | 最低 T [K] | 平均 T [K] | ピーク間 pp [K] | 振幅 [K] | 線形化予測 [K] |")
print("|---|---|---|---|---|---|---|")
print(f"| 0.5 Hz | {hi_l:.1f} | {lo_l:.1f} | {mean_l:.1f} | {pp_l:.1f} | {amp_l:.1f} | {an_low:.1f} |")
print(f"| 50 Hz | {hi_h:.2f} | {lo_h:.2f} | {mean_h:.2f} | {pp_h:.2f} | {amp_h:.2f} | {an_high:.2f} |")
print()
print(f"低周波 0.5 Hz は準静的に大きく振れ (pp {pp_l:.0f} K ≈ 振幅 ±{amp_l:.0f} K)、"
      f"高周波 50 Hz は熱慣性で平滑化される (pp {pp_h:.1f} K)。比 pp(0.5)/pp(50)={pp_l/pp_h:.0f}。")
print("平均電力はどちらも P0 なので平均 T は T0 付近。高周波 PWM (≫1/τ) では T がほぼ一定で、"
      "03 が示したように調光は輝度比例・色度不変。低周波 PWM・位相制御・商用周波のリップルは "
      "T を揺らし、明るさのちらつきと黒体 T 経由のわずかな色変化になる。")
print()

assert pp_l > 100.0, "低周波変調では大きな温度リップル (準静的 ±70 K 級)"
assert pp_h < 10.0, "高周波変調では熱慣性でリップルが小さい"
assert pp_l / pp_h > 15.0, "低周波と高周波でリップル幅が大きく違う"
assert 2650.0 < mean_l < 2820.0 and 2650.0 < mean_h < 2820.0, "平均電力 P0 で平均 T は T0 付近"
assert 45.0 < amp_l < 95.0, "低周波振幅は線形化・準静的予測 ±70 K と同程度"
assert 0.5 < amp_h < 6.0, "高周波振幅は低域通過後の ~2 K 級"
print("assert (3): すべて通過")
print()
print("assert: すべて通過")
