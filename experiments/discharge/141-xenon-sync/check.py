"""Synthetic xenon pulse with unknown onset and quadratic ambient."""
import numpy as np

tau = np.array([0.1, 1.0])
signal = np.array([0.45, 0.55, 0.020, 0.040, 0.030 / 0.75**2])
sigma = 1e-4 / np.sqrt(3)
rng = np.random.default_rng(141)


def design(t, delay):
    flash = -np.diff(np.exp(-np.maximum(t[:, None] - delay, 0) / tau), axis=0)
    return np.column_stack([flash, *(np.diff(t**j) / j for j in (1, 2, 3))])


print("gates theoretical_SD_pct simulated_SD_pct mean_error_pct")
for ticks, pre in [([2, 2, 8, 8, 4], 2), ([2, 2, 2, 7, 7, 4], 3)]:
    t = (np.cumsum(np.r_[0, ticks]) - pre) / 32
    n = len(ticks)
    assert t[-1] - t[0] == 0.75
    a = design(t, 0)
    if n == 6:
        a = np.column_stack([a, np.eye(n)[:, 1]])
    target = np.array([1, 1, 0, 0, 0, 1][:n])
    w = np.linalg.solve(a.T, target)
    assert np.allclose(a.T @ w, target, atol=1e-12, rtol=0)
    sd = sigma * np.linalg.norm(w)
    noise = rng.normal(0, sigma, (200000, n))
    error = (design(t, 0) @ signal + noise) @ w - 1
    print(n, *(f"{100*x:.6f}" for x in (sd, error.std(), error.mean())))
    assert abs(error.mean()) < 0.01 * sd and abs(error.std() / sd - 1) < 0.01

    def bias(us):
        return w @ design(t, us / 1000) @ signal - 1

    shifts = [-40, -31.25, -5, 0, 5, 31.25, 40]
    print("delay_us", *shifts)
    print("bias_pct", *(f"{100*bias(us):.6f}" for us in shifts))
    if n == 5:
        assert bias(-5) < -0.4 and bias(5) > 0.5
        limits = []
        for sign in [-1, 1]:
            lo, hi = 0.0, 5.0
            for _ in range(60):
                mid = (lo + hi) / 2
                if abs(bias(sign * mid)) < 0.01:
                    lo = mid
                else:
                    hi = mid
            assert abs(abs(bias(sign * lo)) - 0.01) < 1e-12
            limits.append(sign * lo * 1000)
        print("1pct_limits_ns", *limits)
    else:
        residual = max(np.max(abs(w @ design(t, dt) - target[:5]))
                       for dt in np.linspace(t[1], t[2], 1001))
        print("max_coeff_error", residual)
        assert residual < 1e-12
        assert min(abs(bias(-40)), abs(bias(40))) > 0.1
