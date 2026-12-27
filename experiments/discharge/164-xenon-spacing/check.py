"""Count reference misses for balanced mixtures of two integer block spacings."""

import numpy as np


def pmf(n, r, persistence=0.0):
    # Keep the state and cumulative count as the final two axes.
    rho = np.broadcast_to(persistence, (n - 1,) + np.shape(persistence)[1:])
    a = np.zeros(rho.shape[1:] + (2, n + 1))
    a[..., 0, 0], a[..., 1, 1] = 1 - r, r
    for p in rho:
        refresh = (1 - p[..., None]) * a.sum(axis=-2)
        a *= p[..., None, None]
        a[..., 0, :] += (1 - r) * refresh
        a[..., 1, 1:] = a[..., 1, :-1] + r * refresh[..., :-1]
        a[..., 1, 0] = 0
    m = a.sum(axis=-2)
    assert np.max(abs(m.sum(axis=-1) - 1)) < 1e-12
    return m


def main_pass(p, q):
    a, b = np.zeros(421 * 5 + 1), np.zeros(91 * 4 + 1)
    a[::5], b[::4] = pmf(421, p), pmf(91, q)
    return np.convolve(a, b)[:170].sum()


good = pmf(64, 0.1)[:13].sum() * main_pass(0.05, 0.0425)
ordinary = pmf(64, 0.286018)[:13].sum()
main = main_pass(0.1081754932 * 0.85, 0.1081754932 * (0.95 - 0.286018))
print("other bounds", ordinary, main)
assert max(ordinary, main) < 0.05


def evaluate(rho):
    risk = pmf(158, 0.15, rho)[..., :17].sum(axis=-1)
    power = (good * pmf(158, 0.05, rho)[..., :17].sum(axis=-1)) ** 6
    return risk, power


short = np.arange(158)
gaps = 8 - np.diff(np.arange(158)[:, None] * short // 157, axis=0)
assert np.all((gaps == 7).sum(axis=0) == short)
flashes = 512 + 4 * (1 + gaps.sum(axis=0))
risk, power = evaluate(0.5**gaps)
valid = (risk <= 0.05) & (power >= 0.8)
i = short[valid][-1]
print("short long risk power references flashes")
for j in [0, i, i + 1, 157]:
    print(j, 157 - j, risk[j], power[j], 579, flashes[j])
print("saved, percent", flashes[0] - flashes[i], 100 * (1 - flashes[i] / flashes[0]))
assert i > 0 and not valid[i + 1 :].any()
assert abs(risk[0] - 0.049739581128380644) < 1e-12
assert np.allclose(
    evaluate(0.5 ** gaps[::-1, i]), [risk[i], power[i]], atol=1e-13, rtol=0
)
fake, _ = evaluate(0.5 ** gaps.mean(axis=0)[None, :])
j = short[fake <= 0.05][-1]
print("mean-spacing shortcut", j, fake[j], risk[j])
assert j > i and risk[j] > 0.05
print("persistence 0.51", *evaluate(0.51 ** gaps[:, i]))
assert evaluate(0.51 ** gaps[:, i])[0] > 0.05
rng = np.random.default_rng(164)
n = 100000
state = rng.random(n) < 0.15
count = state.astype(int)
for k in gaps[:, i]:
    state = np.where(rng.random(n) < 0.5**k, state, rng.random(n) < 0.15)
    count += state
p = np.mean(count <= 16)
sd = np.sqrt(risk[i] * (1 - risk[i]) / n)
print("MC, sd", p, sd)
assert abs(p - risk[i]) < 5 * sd
