"""A virtual observer looking for a weak stripe on simulated wood grain."""
import numpy as np

rng = np.random.default_rng(102)
n = 32
y, x = np.mgrid[:n, :n] - (n - 1) / 2
stripe = np.exp(-0.5 * (x / 1.5) ** 2)
s = (stripe - stripe.mean()).ravel()
unit = s / np.linalg.norm(s)
signal, grain, sigma = .005, .08, .025
m = 16384
phase = rng.uniform(-np.pi, np.pi, m)
print("cycles direction   overlap_sq   raw_SNR   reject_SNR   MC_raw   MC_reject")
for cycles in (1, 2, 4, 8):
    for direction, axis in (("parallel", x), ("cross", y)):
        theta = 2 * np.pi * cycles * axis.ravel() / n
        u = np.stack([np.cos(theta), np.sin(theta)])
        assert np.allclose(u @ u.T, np.eye(2) * n**2 / 2)
        w = unit - 2 / n**2 * (unit @ u.T) @ u
        q = 1 - w @ w
        w /= np.linalg.norm(w)
        weights = np.stack([unit, w])
        assert np.allclose(w @ u.T, 0) and np.allclose(weights.sum(1), 0)
        mean_shift = signal * (weights @ s)
        noise = np.sqrt(sigma**2 + (grain**2 * n**2 / 4) * np.array([q, 0]))
        predicted = mean_shift / noise
        # Include actual per-pixel noise and shifted background, in small batches.
        samples = []
        for ph in np.split(phase, 64):
            im = (1 + grain * np.cos(theta[None, :] + ph[:, None])
                  + sigma * rng.standard_normal((len(ph), n**2)))
            samples.append(im @ weights.T)
        observed = mean_shift / np.vstack(samples).std(axis=0)
        assert np.allclose(predicted, observed, rtol=.03)
        if direction == "cross":
            assert np.allclose(w, unit)
        if cycles == 2 and direction == "parallel":
            assert predicted[0] < predicted[1] / 5
        print(f"{cycles:6d} {direction:9s}", *(f"{a:.6f}" for a in [abs(q), *predicted, *observed]))
