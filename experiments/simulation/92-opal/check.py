"""Ideal spherical cavity, dimensionless luminance and filtered batch estimate."""

import numpy as np

a = rho = 0.38
u = (np.arange(160000) + 0.5) / 80000 - 1
E = (1 - a * u) / (1 + a * a - 2 * a * u) ** 1.5
L = (1 - rho) * E + rho
assert abs(E.mean() - 1) < 1e-9
print("mean", E.mean(), "range", L.min(), L.max())
print("belts mean rms p95 max")
for n in (1, 16, 32):
    x = np.linspace(-1, 1, n + 1)
    F = (x - a) / np.sqrt(1 + a * a - 2 * a * x)
    b = (1 - rho) * np.diff(F) * n / 2 + rho
    e = np.abs(L - np.repeat(b, len(u) // n))
    print(n, b.mean(), np.sqrt(np.mean(e**2)), np.percentile(e, 95), e.max())
    assert abs(b.mean() - 1) < 1e-12
    if n == 16:
        assert np.allclose(L.reshape(n, -1).mean(1), b, atol=1e-8, rtol=0)
rng = np.random.default_rng(92)
w = rng.uniform(0.01, 1, (8, 16))
y = rng.exponential(size=w.shape)
merged = np.sum((w * y).sum(1)) / w.sum()
assert np.isclose(merged, np.average(y, weights=w), rtol=1e-14, atol=0)
print("equal vs weighted", np.mean([0.0, 1.0]), np.average([0.0, 1.0], weights=[1, 3]))
assert np.average([0.0, 1.0], weights=[1, 3]) == 0.75

# C: learn only a proposal for six ideal point lights over a horizontal line.
# Train a fixed random tanh hidden layer with a least-squares output layer.
positions = np.linspace(-2.5, 2.5, 6)


def lux(x):
    return 1 / (1 + (x[:, None] - positions) ** 2) ** 1.5


centers = rng.uniform(-3, 3, 24)


def hidden(x):
    return np.tanh(2 * (x[:, None] - centers))


train = np.linspace(-3, 3, 65)
weights = np.linalg.lstsq(hidden(train), np.log(lux(train)), rcond=1e-5)[0]
test = np.linspace(-3, 3, 513)[1::2]
target = lux(test)
pred = np.exp(hidden(test) @ weights)
q = 0.9 * pred / pred.sum(1, keepdims=True) + 0.1 / 6
for name, prob in [
    ("uniform", np.full_like(q, 1 / 6)),
    ("guided", q),
    ("wrong", q[:, ::-1]),
]:
    estimate = target / prob
    mean = (prob * estimate).sum(1)
    variance = (prob * (estimate - mean[:, None]) ** 2).sum(1)
    assert np.allclose(mean, target.sum(1), rtol=1e-14, atol=0)
    draws = (rng.random((256, 4096, 1)) > prob.cumsum(1)[:, None, :]).sum(2)
    samples = np.take_along_axis(estimate, draws, axis=1)
    assert abs(samples.mean() - mean.mean()) < 6 * np.sqrt(
        variance.mean() / samples.size
    )
    print(name, mean.mean(), samples.mean(), variance.mean(), samples.var(1).mean())
    if name == "uniform":
        baseline = variance.mean()
    if name == "guided":
        assert variance.mean() < baseline
    if name == "wrong":
        assert variance.mean() > baseline
