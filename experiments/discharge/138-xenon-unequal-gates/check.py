"""Integrated xenon flash, fixed time and number of reads. Synthetic data."""

import numpy as np

# 24 ticks in 0.75 ms
cuts = np.array(np.where(np.ones((23, 23, 23), dtype=bool))).T + 1
cuts = cuts[(np.diff(cuts, axis=1) > 0).all(axis=1)]
edges = np.pad(cuts, ((0, 0), (1, 1)), constant_values=(0, 24)) * (0.75 / 24)
width = np.diff(edges, axis=1)
sigma = 1.0e-4 / np.sqrt(3)
x = np.array([0.45, 0.55, 0.020])  # lx s, lx s, background in klx


def design(slow):
    decay = np.exp(-edges[..., None] / np.array([0.1, slow]))
    return np.concatenate((-np.diff(decay, axis=1), width[..., None]), axis=2)


A = design(1.0)
y = A @ x
delta = design(1.2) @ x - y
assert np.all(np.linalg.matrix_rank(A) == 3)
w = np.linalg.pinv(A).swapaxes(1, 2) @ np.array([1.0, 1.0, 0.0])
q = np.linalg.qr(A, mode="complete")[0][:, :, -1]
np.testing.assert_allclose(
    np.einsum("ni,nij->nj", w, A), np.broadcast_to([1.0, 1.0, 0.0], (len(A), 3)), atol=1e-11
)
np.testing.assert_allclose(np.einsum("ni,nij->nj", q, A), 0.0, atol=1e-13)
sd = np.linalg.norm(w, axis=1) * sigma
shift = np.abs((q * delta).sum(axis=1)) / sigma
equal = np.flatnonzero((cuts == [6, 12, 18]).all(axis=1)).item()
best = np.argmin(sd)
detect = np.argmax(shift)
joint = np.argmax(np.where(sd <= 0.95 * sd[equal], shift, -1))
print("candidates", len(A), "joint SD reduction pct", 100 * (1 - sd[joint] / sd[equal]))
rng = np.random.default_rng(138)
noise = rng.normal(0, sigma, (200000, 4))
print("ticks SD_pct trial_SD_pct bias_pct shift false_pct power_pct")
for i in [equal, best, detect, joint]:
    err = (noise + y[i]) @ w[i] - 1
    false = (np.abs((noise + y[i]) @ q[i]) > 3 * sigma).mean()
    power = (np.abs((noise + y[i] + delta[i]) @ q[i]) > 3 * sigma).mean()
    assert abs(err.std() / sd[i] - 1) < 0.01 and abs(err.mean()) < 0.01 * sd[i]
    assert 0.002 < false < 0.0035
    print(
        np.rint(width[i] * 32).astype(int),
        f"{100 * sd[i]:.6f} {100 * err.std():.6f} {100 * delta[i] @ w[i]:.6f} {shift[i]:.5f} {100 * false:.4f} {100 * power:.4f}",
    )
assert sd[joint] < sd[equal] and shift[joint] > shift[equal]
