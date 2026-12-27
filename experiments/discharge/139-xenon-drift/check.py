"""Synthetic xenon flash, unknown ambient ramp, 0.75 ms observation."""
import numpy as np

rng = np.random.default_rng(139)
sigma = 1e-4 / np.sqrt(3)
print("ticks bg rank residual_dof theory_SD% trial_SD% bias_ramp% trial_bias% bias_curve%")
for ticks in ([2, 8, 9, 5], [2, 4, 4, 9, 5]):
    t = np.cumsum([0, *ticks]) / 32  # ms
    e = -np.diff(np.exp(-t[:, None] / [0.1, 1.0]), axis=0)
    full = np.column_stack([e, np.diff(t), np.diff(t**2) / 2])
    y = full @ [0.45, 0.55, 0.020, 0.040]
    curve = np.diff(t**3) / 3 * (0.030 / t[-1]**2)
    noise = rng.normal(0, sigma, (200000, len(ticks)))
    for n in [3, 4]:
        a = full[:, :n]
        rank = np.linalg.matrix_rank(a)
        assert rank == n
        target = np.array([1., 1., 0., 0.])[:n]
        w = np.linalg.pinv(a).T @ target
        np.testing.assert_allclose(a.T @ w, target, atol=1e-11, rtol=0)
        sd = sigma * np.linalg.norm(w)
        bias = y @ w - 1
        err = (y + noise) @ w - 1
        assert abs(err.std() / sd - 1) < 0.01
        assert abs(err.mean() - bias) < 0.01 * sd
        if n == 3:
            assert abs(bias) > 0.01
            base = sd
        else:
            assert abs(bias) < 1e-11 and sd > base
            assert abs(curve @ w) > 0.01
        print(ticks, n-3, rank, len(ticks)-rank,
              *(f"{100*z:.6f}" for z in [sd, err.std(), bias, err.mean(), curve @ w]))
    print("ramp crossover lx", 30 * np.sqrt(sd**2 - base**2) / abs(0.040 * (np.linalg.pinv(full[:, :3]) @ full[:, 3])[:2].sum()))
