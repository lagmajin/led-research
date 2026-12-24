# ============================================================
# 15-candle-flame: ろうそく (すすの熱放射 + 1/f ゆらぎ)
#
#   問い 1: ろうそくの炎の色 (0.55, 0.41、色温度 1819 K) は何 K の黒体で表せるか。
#           放射束あたりの視感効率 K_rad と効率 (lm/W) はいくらか
#   問い 2: 光度 1 cd (全光束 4π lm = 12.57 lm) と炎の面積から平均輝度 L を出すと、
#           実測の炎の輝度 (5-10 cd/in²) と合うか
#   問い 3: 炎のゆらぎ (1/f ノイズ) を生成し、変調の深さとスペクトル指数を再現できるか
#
#   前提:
#   - 等色関数は Wyman, Sloan, Shirley (2013) の解析近似。黒体は LAM (360-830 nm、0.5 nm)。
#   - 実測: パラフィンろうそくの炎の色度 (0.55, 0.41)、色温度 1819 K (平均)、
#     光度 1.0-2.2 cd、発光効率 0.27 lm/W、ろうそく 1 本で約 13 lm・80 W
#     (ScienceDirect「Unveiling the mythical candles」2020、Comptes Rendus 2018、
#     Nordhaus 1996)。標準ろうそく 1 cd = 4π lm = 12.57 lm。
#     分光比から求めた等価黒体温度は 1970 K、灯油ランプは 1910 K (QUT「Lighting
#     ancient and modern」2007)。炎の輝度は灯油炎で 5-10 cd/in² (Luckiesh「Artificial Light」)。
#   - 炎のゆらぎ: 光度の時間変化 I(t) = I0 (1 + m x(t))。x(t) は 1/f ノイズ
#     (パワースペクトル S(f) ∝ 1/f)。サンプル数 6000、サンプリング 100 Hz (60 秒)、seed 42。
#     変調の深さ m = 0.12 (12%)。スペクトル指数は 0.1-10 Hz の対数回帰で測る。
# ============================================================
import numpy as np

h = 6.62607015e-34
c = 2.99792458e8
kB = 1.380649e-23
sigma = 5.670374419e-8


def g(lam, mu, s_lo, s_hi=None):
    s = s_lo if s_hi is None else np.where(lam < mu, s_lo, s_hi)
    return np.exp(-0.5 * ((lam - mu) / s) ** 2)


def cmf(lam):
    x = (1.056 * g(lam, 599.8, 37.9, 31.0) + 0.362 * g(lam, 442.0, 16.0, 26.7)
         - 0.065 * g(lam, 501.1, 20.4, 26.2))
    y = 0.821 * g(lam, 568.8, 46.9, 40.5) + 0.286 * g(lam, 530.9, 16.3, 31.1)
    z = 1.217 * g(lam, 437.0, 11.8, 36.0) + 0.681 * g(lam, 459.0, 26.0, 13.8)
    return x, y, z


def planck_nm(lam_nm, T):
    lam = lam_nm * 1e-9
    return (2 * h * c**2 / lam**5) / np.expm1(h * c / (lam * kB * T)) * 1e-9


LAM = np.arange(360.0, 831.0, 0.5)
RGB_FROM_XYZ = np.array([[3.2406, -1.5372, -0.4986],
                         [-0.9689, 1.8758, 0.0415],
                         [0.0557, -0.2040, 1.0570]])


def xy_of(XYZ):
    s = XYZ.sum()
    return XYZ[0] / s, XYZ[1] / s


def cct_mccamy(x, y):
    n = (x - 0.3320) / (y - 0.1858)
    return -437.0 * n**3 + 3601.0 * n**2 - 6861.0 * n + 5514.31


def xyz_grid(spd):
    x, y, z = cmf(LAM)
    return np.array([np.trapezoid(spd * x, LAM),
                     np.trapezoid(spd * y, LAM),
                     np.trapezoid(spd * z, LAM)])


def fmt(v):
    return "(" + ", ".join(f"{float(x):.4g}" for x in v) + ")"


X_CANDLE = np.array([0.55, 0.41])

# ---------------- 1. 黒体の等価温度 ----------------
print("### 1. ろうそくの色 (0.55, 0.41) に合う黒体温度")
print()
print("| T [K] | x | y | 色温度 (McCamy) [K] | K_rad [lm/W_rad] | 輝度 Y [cd/m²] |")
print("|---|---|---|---|---|---|")
best = None
rows = {}
for T in np.arange(1500.0, 2251.0, 50.0):
    X = xyz_grid(planck_nm(LAM, T))
    x, y = xy_of(X)
    d = np.hypot(x - X_CANDLE[0], y - X_CANDLE[1])
    Y = 683.0 * X[1]
    K = Y / (sigma * T**4 / np.pi)
    rows[T] = (x, y, cct_mccamy(x, y), K, Y, d)
    if best is None or d < best[0]:
        best = (d, T, x, y)
    if T in (1600.0, 1700.0, 1800.0, 1900.0, 2000.0, 2100.0):
        print(f"| {T:.0f} | {x:.4f} | {y:.4f} | {cct_mccamy(x, y):.0f} | {K:.2f} | {Y:.3g} |")
# 細かい格子で再探索
T_fine = np.arange(1500.0, 2251.0, 1.0)
d_fine = []
for T in T_fine:
    X = xyz_grid(planck_nm(LAM, T))
    x, y = xy_of(X)
    d_fine.append(np.hypot(x - X_CANDLE[0], y - X_CANDLE[1]))
T_eq = float(T_fine[int(np.argmin(d_fine))])
X_eq = xyz_grid(planck_nm(LAM, T_eq))
x_eq, y_eq = xy_of(X_eq)
Y_eq = 683.0 * X_eq[1]
K_eq = Y_eq / (sigma * T_eq**4 / np.pi)
rgb_eq = RGB_FROM_XYZ @ (X_eq / X_eq[1])
print()
print(f"最も近い黒体温度 T_eq = {T_eq:.0f} K: xy = ({x_eq:.4f}, {y_eq:.4f})、"
      f"色度差 {min(d_fine):.4f}、McCamy {cct_mccamy(x_eq, y_eq):.0f} K。")
print(f"K_rad = {K_eq:.2f} lm/W_rad、輝度 Y = {Y_eq:.3g} cd/m²、線形 RGB (Y = 1) = {fmt(rgb_eq)}。")
print(f"McCamy 色温度 {cct_mccamy(x_eq, y_eq):.0f} K は実測 1819 K に近い。分光比から求めた等価"
      f" 黒体温度 1970 K より低いのは、炎が黒体ではなく、すすの熱放射とガスのバンドが混ざるため。")
print()
assert 1740.0 < T_eq < 1820.0
assert min(d_fine) < 0.01

# ---------------- 2. 光度・全光束・輝度・効率 ----------------
PHI = 4 * np.pi * 1.0   # 1 cd の全光束 [lm]
A_FLAME = 5.0e-4        # 炎の表面積の目安 5 cm²
L_FLAME = PHI / (np.pi * A_FLAME)
print("### 2. 1 cd のろうそく: 全光束・炎の面積・平均輝度・効率")
print()
print("| 量 | 値 |")
print("|---|---|")
print(f"| 光度 I [cd] | 1.0 |")
print(f"| 全光束 Φ = 4π I [lm] | {PHI:.2f} |")
print(f"| 炎の面積 A [cm²] | {A_FLAME * 1e4:.1f} |")
print(f"| 平均輝度 L = Φ/(π A) [cd/m²] | {L_FLAME:.0f} |")
print(f"| 実測の灯油炎の輝度 5-10 cd/in² [cd/m²] | {5 / 0.0254**2:.0f}-{10 / 0.0254**2:.0f} |")
print(f"| 効率 (80 W のろうそく) = Φ / 80 W [lm/W] | {PHI / 80.0:.3f} |")
print(f"| 実測の効率 0.16-0.27 lm/W | — |")
print()
print(f"炎の面積を 5 cm² とすると L = {L_FLAME:.0f} cd/m² で、実測の灯油炎の下限 "
      f"({5 / 0.0254**2:.0f}) とほぼ同じ。ろうそくの炎は灯油より少し小さい。")
print(f"効率は 1 cd で {PHI / 80:.2f} lm/W、実測 0.16-0.27 lm/W と同じ桁 (1 cd より明るい")
print("ろうそくでは 0.27 lm/W)。")
print()
assert 4000.0 < L_FLAME < 16000.0
assert 0.1 < PHI / 80.0 < 0.35

# ---------------- 3. 1/f ゆらぎの生成と検証 ----------------
rng = np.random.default_rng(42)
FS = 100.0
N = 6000
white = rng.standard_normal(N)
F = np.fft.rfft(white)
freq = np.fft.rfftfreq(N, d=1.0 / FS)
filter_amp = np.zeros_like(freq)
filter_amp[1:] = 1.0 / np.sqrt(freq[1:])   # 振幅 ∝ f^{-1/2} → パワー ∝ 1/f
x_t = np.fft.irfft(F * filter_amp, n=N)
x_t = (x_t - x_t.mean()) / x_t.std()
M_MOD = 0.12
I_t = 1.0 + M_MOD * x_t
I_t = np.clip(I_t, 0.1, None)
mod_rms = float(np.std(I_t) / np.mean(I_t))
# パワースペクトル (ピリオドグラム) を 0.1-10 Hz で対数回帰
P = np.abs(np.fft.rfft(I_t - I_t.mean())) ** 2
sel = (freq >= 0.1) & (freq <= 10.0)
slope = float(np.polyfit(np.log10(freq[sel]), np.log10(P[sel] + 1e-30), 1)[0])
# 自己相関の半値幅 (時間スケールの目安)
ac = np.correlate(x_t, x_t, mode="full")[N - 1:]
ac = ac / ac[0]
half = np.where(ac < 0.5)[0]
tau_half = float(half[0] / FS) if len(half) else float("nan")
print("### 3. 1/f ゆらぎ (6000 サンプル、100 Hz、60 s、seed 42、変調 m = 12%)")
print()
print("| 量 | 値 |")
print("|---|---|")
print(f"| 変調の RMS (std / 平均) | {mod_rms:.4f} |")
print(f"| パワースペクトルの指数 (0.1-10 Hz の回帰) | {slope:.3f} (目標 -1.0) |")
print(f"| 自己相関の半値幅 | {tau_half:.2f} s |")
print(f"| I(t) の最小 / 最大 | {I_t.min():.3f} / {I_t.max():.3f} |")
print()
print("1/f ノイズに 12% の振幅変調をかけると、変調の深さは 12%、スペクトル指数は -1 に近く、")
print("数秒の時間スケールのゆらぎができる。炎のゆらぎの時間モデルとしてこの 2 つを使える。")
print()
assert 0.09 < mod_rms < 0.15
assert -1.35 < slope < -0.65
assert 0.2 < tau_half < 5.0
print("assert: すべて通過")
