"""Shared jump budget, minimax mean and conservative independent count test."""
import numpy as np

rng = np.random.default_rng(189)
n = 262144
alpha, delta = 0.000415, 0.0000415
r = np.sqrt(-np.log(delta) / (2 * 2750000))
t = (np.arange(16) + 0.5) / 16
left = 0.002 * (0.125 + t)
right = left + 0.001 * (1 - np.exp(-8 * t))


def q(b, p=0.64):
    a = 0.05 + 0.9 * b
    return (1 + p) * a / (1 + p * a)


def lower(j, a, b):
    return q(0.5 - r - np.r_[left[:j] + a, right[:16-j] + b]).mean()


def cutoff(u):
    lo, hi = 0., u
    for _ in range(60):
        x = (lo + hi) / 2
        kl = x*np.log(x/u) + (1-x)*np.log((1-x)/(1-u))
        if n*kl > -np.log(alpha-delta):
            lo = x
        else:
            hi = x
    return int(n*lo)


draw = rng.binomial(n, q(0.5, 0.60), 200000)
print("J j mean k box_j box_k power box_power")
for J in (0., .001, .002, .004, .006):
    ends = np.array([[lower(j, J, 0), lower(j, 0, J)] for j in range(17)])
    worst = ends.min(axis=1)
    box = np.array([lower(j, J, J) for j in range(17)])
    for j in range(17):
        grid = [lower(j, a, J-a) for a in np.linspace(0, J, 101)]
        assert abs(min(grid)-worst[j]) < 1e-14 and worst[j] >= box[j]
    j, h = worst.argmax(), box.argmax()
    k, m = cutoff(worst[j]), cutoff(box[h])
    assert k >= m
    if J == .004:
        assert j == 8 and h != j and k > m
    print(f"{J:.3f} {j} {worst[j]:.8f} {k} {h} {m} {(draw<=k).mean():.6f} {(draw<=m).mean():.6f}")
