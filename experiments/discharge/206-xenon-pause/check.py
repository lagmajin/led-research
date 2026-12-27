"""Transient mean of cubic xenon statistics following an idle interval."""

from math import comb
import numpy as np

rng = np.random.default_rng(206)
p = 0.1
states = np.array([3.0, -1 / 3])
N = 4096
t = 8 / 3
s = 0.95


def transition(r, prob):
    return r * np.eye(2) + (1 - r) * np.array([prob, 1 - prob])


def conditional(r, n):
    # Coefficients indexed by order, initial state, terminal state.
    z = np.array([np.diag(comb(64, i) * states**i) for i in range(4)])
    step = z @ transition(r, p)
    for _ in range(n.bit_length() - 1):
        step = np.array(
            [sum(step[j] @ step[i - j] for j in range(i + 1)) for i in range(4)]
        )
    return step[3].sum(axis=1) / comb(64 * n, 3)


def means(r, n, gap):
    b = N // n
    m = conditional(r, n)
    base = np.array([p, 1 - p]) @ m
    k = (N * N + gap) // (N + gap)
    u = s**gap
    rho = u * r**N
    block = (1 - r**N) / (b * (1 - r**n))
    weight = (1 - u) / (1 - rho) * (1 - (1 - rho**k) / (k * (1 - rho)))
    slope = (m[0] - m[1]) * block * weight
    # Independent vector iteration, retaining each starting distribution.
    active = np.linalg.matrix_power(transition(r, p), n)
    for delta in [-0.01, 0.01, rng.uniform(-0.05, 0.05)]:
        idle = np.linalg.matrix_power(transition(s, p + delta), gap)
        prob = np.array([p, 1 - p])
        total = 0.0
        for j in range(k):
            for _ in range(b):
                total += prob @ m
                prob = prob @ active
            prob = prob @ idle
        assert np.isclose(total / (k * b), base + delta * slope, atol=1e-8, rtol=0)
    return base, slope


print("n gap K low_shift_pct high_shift_pct delta_max feasible_at_001")
for n, gap in [(512, 3), (1024, 16), (2048, 21)]:
    m, c = np.array([means(r, n, gap) for r in [0.9985, 0.9995]]).T
    assert np.all(c > 0)
    # Every lower bound on gain must not exceed either upper bound.
    lim = np.min(
        (1.4 * m[:, None] - 0.6 * m[None, :]) / (1.4 * c[:, None] + 0.6 * c[None, :])
    )

    def feasible(d):
        return np.min(m - d * c) > 0 and max(0.6 * t / (m - d * c)) <= min(
            1.4 * t / (m + d * c)
        )

    assert feasible(min(0.1, lim - 1e-7)) and not feasible(lim + 1e-7)
    assert feasible(0.01) == (n != 2048)
    print(
        n,
        gap,
        (N * N + gap) // (N + gap),
        *[f"{v:.6f}" for v in c / m],
        f"{min(0.1, lim):.8f}",
        feasible(0.01),
    )
