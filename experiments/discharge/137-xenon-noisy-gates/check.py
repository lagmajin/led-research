"""Fixed-window synthetic xenon photometry with independent read noise."""
import numpy as np

H = np.array([0.45, 0.55])  # lx s
BG = 20.0  # lx
SIGMA = 1e-4 / np.sqrt(3)  # lx s per read
T = 0.75  # ms


def design(n, slow):
    edges = np.linspace(0, T, n + 1)[:, None]
    flash = -np.diff(np.exp(-edges / np.array([0.1, slow])), axis=0)
    return np.column_stack((flash, np.ones(n)))


def main():
    rng = np.random.default_rng(137)
    sd = {}
    print("n SD_pct MC_SD_pct bias_1.2_pct reject_1.0_pct reject_1.2_pct")
    for n in (3, 4, 6, 8, 12, 16, 24, 48):
        a = design(n, 1.0)
        w = np.linalg.lstsq(a.T, [1., 1., 0.], rcond=None)[0]
        np.testing.assert_allclose(w @ a, [1, 1, 0], atol=1e-12, rtol=0)
        x = np.r_[H, BG * T / (1000 * n)]
        y = a @ x
        delta = design(n, 1.2) @ x - y
        sd[n] = SIGMA * np.linalg.norm(w)
        noise = rng.normal(0, SIGMA, (50000, n))
        err = (noise + y) @ w - H.sum()
        assert abs(err.mean()) < 0.02 * sd[n]
        assert abs(err.std() / sd[n] - 1) < 0.015
        rates = "NA NA"
        if n > 3:
            # Matched residual for a preselected alternative lifetime.
            basis = np.linalg.qr(a, mode='complete')[0][:, 3:]
            q = basis @ (basis.T @ delta)
            q /= np.linalg.norm(q)
            np.testing.assert_allclose(q @ a, 0, atol=1e-12)
            z = (noise + y) @ q / SIGMA
            fp = np.mean(np.abs(z) > 3)
            power = np.mean(np.abs(z + delta @ q / SIGMA) > 3)
            assert 0.0015 < fp < 0.004
            if n == 6:
                assert fp < power < 0.15
            rates = f"{100*fp:.4f} {100*power:.4f}"
        print(f"{n} {100*sd[n]:.6f} {100*err.std():.6f} {100*(w @ delta):.6f} {rates}")
    assert min(sd, key=sd.get) == 4
    print('reads saved pct 48 to 4', 100 * (1 - 4 / 48))
    assert sd[6] < sd[3] < sd[48]
    print("minimum tested", min(sd, key=sd.get))


if __name__ == "__main__":
    main()
