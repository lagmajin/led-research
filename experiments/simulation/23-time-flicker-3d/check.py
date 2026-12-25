# ============================================================
# 23-time-flicker-3d: 3D 照明シミュレータに時間軸 (調光・PWM・ちらつき) を接続
#
#   問い:
#   1. 3D の床面照度 E(x) は光源輝度に線形 (20 で調光 0.300 を確認)。理想 PWM
#      (高速 on/off, デューティ d) の時間平均は E_avg = d E_full になり、色比
#      (RGB/E) は変わらない (03 の PWM 色度不変を空間で) か (分類 A)。
#   2. フィラメントの熱慣性 (22 の C dT/dt=P_in-kT^4, τ) で電力リップルが温度・
#      光束に平滑化されると、低周波変調は床照度が大きくちらつき、高周波は平滑か。
#      平均電力 P0 なら時間平均の照度は変調前 E0 に戻るか (分類 A/B/E)。
#
#   前提:
#   - 空間は 20 の簡易版: 床 z=0・法線 +z、LED パネル (矩形・冷色) と電球 (等方点・
#     暖色) の 2 灯。面/点光源のランバート直接光のみで遮蔽・相互反射なし (20/21 が検証)。
#   - 時間モデルは 22 と同じ P0=60W, T0=2800K, τ=0.1s, δP=0.1P0 の正弦波変調。
#     光束倍率は m(t)=(T(t)/T0)^4 (放射 T^4 に対する線形化の範囲)。可視光束の温度
#     指数は T^4 より急だが、低域通過と周波数差・平均不変の結論は同じ (22, 01/06)。
#   - PWM は理想的な電気的 on/off (LED/平均化された白熱) 。白熱の高周波 PWM では T は
#     22 のようにほぼ一定で、いずれも高速ならちらつかず平均は d E0。
#   - 数値積分: 空間は Gauss-Legendre、熱は RK4。乱数なし。
# ============================================================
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


def rect(center, normal, tangent, h1, h2, L, color, n1=40, n2=40):
    n = np.asarray(normal, float); n /= np.linalg.norm(n)
    t1 = np.asarray(tangent, float); t1 = t1 - n * np.dot(t1, n); t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1); t2 /= np.linalg.norm(t2)
    tu, wu = gl(n1); tv, wv = gl(n2)
    U, V = np.meshgrid(h1 * tu, h2 * tv, indexing='ij')
    WU, WV = np.meshgrid(h1 * wu, h2 * wv, indexing='ij')
    X = np.asarray(center, float) + t1 * U[..., None] + t2 * V[..., None]
    return dict(kind='area', X=X.reshape(-1, 3),
                Ns=np.broadcast_to(n, X.shape).copy().reshape(-1, 3),
                W=(WU * WV).reshape(-1), L=float(L), color=np.asarray(color, float))


def point(pos, I, color):
    return dict(kind='point', X=np.asarray(pos, float)[None, :], I=float(I),
                color=np.asarray(color, float))


def irradiance(emitters, P, N, chunk=16):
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
                cs = (tl * Ns[None]).sum(-1) / r
                cr = ((-tl) * Nb[:, None, :]).sum(-1) / r
                val = (L * W[None] * np.maximum(cs, 0) * np.maximum(cr, 0) / r2).sum(1)
            else:
                X, I = em['X'], em['I']
                tl = Pb[:, None, :] - X[None, :, :]
                r2 = (tl * tl).sum(-1); r = np.sqrt(r2)
                cr = ((-tl) * Nb[:, None, :]).sum(-1) / r
                val = (I * np.maximum(cr[:, 0], 0) / r2[:, 0])
            E[s:s + Pb.shape[0]] += val
            Ergb[s:s + Pb.shape[0]] += val[:, None] * col[None, :]
    return E, Ergb


# ---------------- 熱モデル (22 と同じ、小信号ではなく全非線形 T^4) ----------------
P0, T0, TAU = 60.0, 2800.0, 0.1
K_RAD = P0 / T0 ** 4
C_TH = 4.0 * P0 * TAU / T0
D_P = 0.1 * P0


def rk4(T, t, dt, fmod):
    pin = lambda tt: P0 + D_P * np.sin(2 * np.pi * fmod * tt)
    f = lambda TT, tt: (pin(tt) - K_RAD * TT ** 4) / C_TH
    k1 = f(T, t)
    k2 = f(T + .5 * dt * k1, t + .5 * dt)
    k3 = f(T + .5 * dt * k2, t + .5 * dt)
    k4 = f(T + dt * k3, t + dt)
    return T + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def steady_cycle(fmod, dt, t_end, start):
    n = int(round(t_end / dt)); T = T0; ts = []; Ts = []
    for i in range(n):
        t = i * dt
        T = rk4(T, t, dt, fmod)
        if (i + 1) * dt >= start:
            ts.append(t + dt); Ts.append(T)
    return np.array(ts), np.array(Ts)


# ---------------- 3D シーン: 床 + LED パネル + 電球 ----------------
g = np.linspace(-2.5, 2.5, 15)
GX, GY = np.meshgrid(g, g, indexing='xy')
G = np.stack([GX.ravel(), GY.ravel(), np.zeros(GX.size)], axis=1)
GN = np.tile([0., 0., 1.], (G.shape[0], 1))
panel = rect((1.2, 0, 2.4), (0, 0, -1), (1, 0, 0), .3, .3, 2860, (.90, .95, 1.00))
bulb = point((-1.4, 0, 1.2), 806 / (4 * np.pi), (1.00, .72, .45))
lamps = [panel, bulb]

E0, RGB0 = irradiance(lamps, G, GN)

pts = np.array([[0, 0, 0], [1.2, 0, 0], [-1.4, 0, 0], [2.5, 2.5, 0]], float)
labs = ["管/中央", "パネル真下", "電球真下", "隅 (2.5,2.5)"]
Ep, RGBp = irradiance(lamps, pts, np.tile([0., 0., 1.], (4, 1)))
Phi_panel = np.pi * 4 * .3 ** 2 * 2860
Phi_bulb = 806.0

print("### 0. 3D シーン (床 z=0): LED パネル 3235 lm + 電球 806 lm")
print()
print("| 床の点 | E [lux] | 表示 RGB |")
print("|---|---|---|")
for i, lab in enumerate(labs):
    r, gg, b = RGBp[i] / max(RGBp[i].max(), 1e-9)
    print(f"| {lab} | {Ep[i]:.1f} | ({r:.2f},{gg:.2f},{b:.2f}) |")
print(f"\n床面 最大 {E0.max():.0f} lux、平均 {E0.mean():.0f} lux。パネル Φ={Phi_panel:.0f} lm、電球 Φ={Phi_bulb:.0f} lm。")
print()

# ---------------- 1. 理想 PWM 調光: 平均 = d E_full、色度比不変 ----------------
duty = 0.3
phase = np.linspace(0, 1, 1000, endpoint=False)
m_pwm = (phase < duty).astype(float)
mean_pwm = m_pwm.mean()
E_pwm_avg = mean_pwm * E0
RGB_pwm_avg = mean_pwm * RGB0
ratio_full = RGB0 / np.maximum(E0[:, None], 1e-12)
ratio_pwm = RGB_pwm_avg / np.maximum(E_pwm_avg[:, None], 1e-12)
chroma_diff = np.abs(ratio_full - ratio_pwm).max()

print("### 1. 理想 PWM 調光 (デューティ d=0.3, 高速 on/off) の時間平均")
print()
print(f"PWM 倍率の時間平均 = {mean_pwm:.4f} (d={duty})。平均床照度 = d × 全灯 E。")
print(f"色度比 RGB/E の全灯と平均の最大差 = {chroma_diff:.2e} (PWM は色を変えない, 03)。")
print(f"中央床点: 全灯 {Ep[0]:.1f} lux → PWM 平均 {duty*Ep[0]:.1f} lux (on={Ep[0]:.1f}, off=0)。")
print()

assert abs(mean_pwm - duty) < 1e-12, "PWM 平均倍率はデューティに等しい"
assert np.allclose(E_pwm_avg, duty * E0, rtol=1e-9), "平均照度は d E_full (輸送の線形性)"
assert np.allclose(RGB_pwm_avg, duty * RGB0, rtol=1e-9), "平均 RGB も d 倍"
assert chroma_diff < 1e-10, "PWM 平均で色度比は不変 (03 の色度不変を空間で)"
print("assert (1): すべて通過")
print()

# ---------------- 2. 熱リップルによる時間ちらつき (低/高周波) ----------------
print("### 2. 熱慣性とちらつき: 電力変調 δP=0.1P0 の定常サイクル (全非線形 T^4)")
print()
print("| 変調 f | T 最小 [K] | T 最大 [K] | 平均 m=<(T/T0)^4> | m 最小 | m 最大 | ちらつき幅 (max-min)/mean |")
print("|---|---|---|---|---|---|---|")
results = {}
for fmod, dt, te, start, tag in [(0.5, 1e-3, 6.0, 4.0, "低周波 0.5 Hz"),
                                (50.0, 1e-4, 0.6, 0.5, "高周波 50 Hz")]:
    ts, Ts = steady_cycle(fmod, dt, te, start)
    m = (Ts / T0) ** 4
    mm = m.mean(); mn, mx = m.min(), m.max()
    depth = (mx - mn) / mm
    results[fmod] = dict(ts=ts, m=m, mm=mm, depth=depth, T=Ts, Ecenter_full=Ep[0])
    print(f"| {tag} | {Ts.min():.1f} | {Ts.max():.1f} | {mm:.4f} | {mn:.4f} | {mx:.4f} | {depth:.3f} |")
print()

lo, hi = results[0.5], results[50.0]
ratio_depth = lo['depth'] / hi['depth']
print(f"低周波は ±{lo['depth']/2*100:.1f}% の光束が周期変動 (pp {lo['depth']*100:.0f}%)、"
      f"高周波は ±{hi['depth']/2*100:.2f}% (pp {hi['depth']*100:.1f}%)。比 {ratio_depth:.0f} 倍。")
print("平均電力は P0 なので <T^4>=T0^4、時間平均の照度は変調前 E0 に戻る。")
print()

# 時間平均フィールドが E0 に戻るか (平均 m ≈ 1)
for fmod, res in results.items():
    E_t = res['m'][:, None] * E0[None, :]          # (時刻, 受点)
    E_time_mean = E_t.mean(0)
    res['field_mean_err'] = np.abs(E_time_mean - E0).max() / E0.max()

# 低周波の中央床点 E(t) を 4 位相で
mlo = lo['m']; n = mlo.size
ph_idx = [0, n // 4, n // 2, 3 * n // 4]
print("低周波 0.5 Hz の中央床点 照度 E(t) (1 周期の 4 位相):")
print()
print("| 位相 | m(t) | E [lux] |")
print("|---|---|---|")
for k, lab in zip(ph_idx, ["0", "T/4", "T/2", "3T/4"]):
    print(f"| {lab} | {mlo[k]:.3f} | {mlo[k]*Ep[0]:.1f} |")
print()

assert abs(lo['mm'] - 1) < 0.02 and abs(hi['mm'] - 1) < 0.02, "平均光束倍率は 1 (平均電力 P0)"
assert 0.15 < lo['depth'] < 0.23, "低周波のちらつきは pp ~19% (準静的 ±10% 電力)"
assert hi['depth'] < 0.015, "高周波は熱慣性で平滑化 (pp 1% 未満)"
assert ratio_depth > 15, "低周波と高周波でちらつき幅が大きく違う (22 の低域通過)"
assert lo['field_mean_err'] < 0.03 and hi['field_mean_err'] < 0.03, "時間平均した床照度は E0 に戻る"
print("assert (2): すべて通過")
print()
print("assert: すべて通過")
