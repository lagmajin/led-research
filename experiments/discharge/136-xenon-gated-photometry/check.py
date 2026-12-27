"""Synthetic xenon photometry, SI except gate and decay times in milliseconds."""

import numpy as np

TAU = np.array([0.1, 1.0])
H = np.array([0.45, 0.55])  # lx s
BG = 20.0  # lx
EPS = 1e-4  # lx s per gate, absolute deterministic error bound


def gates(d, tau=TAU, count=3):
    """Columns map pulse exposures and background *per gate* to meter readings."""
    u = -np.expm1(-d / tau)
    k = np.arange(count)[:, None]
    return np.column_stack((u * np.exp(-k * d / tau), np.ones(count)))


def weights(d):
    """w dot y integrates the flash only, with a constant ambient level."""
    u, v = -np.expm1(-d / TAU)
    slope = (u + v) / (u * v) ** 2
    offset = 1 / u**2 - np.exp(-d / TAU[0]) * slope
    return np.array([offset, slope - offset, -slope])


def main():
    rng = np.random.default_rng(136)
    print("gate_ms  raw3_loss_pct  corrected  worst_pct  uniform_sd_pct")
    for d in (0.05, 0.1, 0.25, 0.5, 1.0):
        m = gates(d)
        w = weights(d)
        np.testing.assert_allclose(w @ m, [1, 1, 0], atol=2e-12, rtol=0)
        x = np.r_[H, BG * d / 1000]
        y = m @ x
        # Integrate the underlying continuous signal independently.
        t, v = np.polynomial.legendre.leggauss(32)
        ms = (np.arange(3)[:, None] + (t + 1) / 2) * d
        lx = BG + np.exp(-ms[..., None] / TAU) @ (1000 * H / TAU)
        np.testing.assert_allclose(lx @ v * d / 2000, y, atol=1e-13, rtol=0)
        raw_loss = H @ np.exp(-3 * d / TAU)
        np.testing.assert_allclose(y.sum() - 3 * x[-1], H.sum() - raw_loss, atol=1e-14)
        worst = EPS * np.linalg.norm(w, ord=1)
        err = (y + EPS * np.sign(w)) @ w - H.sum()
        np.testing.assert_allclose(err, worst, atol=1e-12, rtol=0)
        sd = EPS * np.linalg.norm(w) / np.sqrt(3)
        noise = rng.uniform(-EPS, EPS, (100000, 3)) @ w
        assert abs(noise.std() / sd - 1) < 0.01
        assert abs(noise.mean()) < 0.015 * sd
        assert np.abs(noise).max() <= worst
        print(f"{d:.2f} {100 * raw_loss:.6f} {y @ w:.8f} {100 * worst:.6f} {100 * sd:.6f}")

    # Two positive flashes with identical first two gates and different ambient.
    d = 0.25
    m = gates(d)
    w = weights(d)
    a = np.r_[H, BG * d / 1000]
    b = np.r_[a[:2] - np.linalg.solve(m[:2, :2], np.full(2, 0.02)), a[-1] + 0.02]
    assert np.all(b > 0)
    np.testing.assert_allclose(m[:2] @ a, m[:2] @ b, atol=1e-14, rtol=0)
    assert abs(a[:2].sum() - b[:2].sum()) > 0.05
    print("weights", w)
    print("H_fast H_slow background_lx y0 y1 y2 total")
    for x in (a, b):
        print(*(f"{v:.8f}" for v in [*x[:2], x[2] * 1000 / d, *(m @ x), (m @ x) @ w]))

    # Actual slow lifetime differs from the one used to calibrate the filter.
    slow = np.linspace(0.8, 1.2, 401)
    estimates = np.array([w @ gates(d, np.array([TAU[0], t])) @ a for t in slow])
    errors = np.abs(estimates - H.sum()) * 100
    assert errors.max() > 10 and errors[200] < 1e-10
    print("slow_mismatch_abs_pct p50 p95 max", np.percentile(errors, [50, 95, 100]))
    print("slow_mismatch_extremes", estimates[[0, -1]])
    n = int(np.ceil(-TAU[1] * np.log(1e-3) / d))
    assert np.exp(-n * d / TAU[1]) <= 1e-3 < np.exp(-(n - 1) * d / TAU[1])
    print("direct_gates corrected_gates saved_pct", n, 3, 100 * (1 - 3 / n))


if __name__ == "__main__":
    main()
