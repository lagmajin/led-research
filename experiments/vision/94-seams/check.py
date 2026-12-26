"""Equal histograms, unequal spatial arrangement of noise magnitudes."""
import numpy as np

rng = np.random.default_rng(94)
L = A = 10.0
n = 256
x = np.arange(-n, n)
# Each column contains 128 balanced pairs, shuffled independently.
sign = rng.permuted(np.tile([-1.0, 1.0], (len(x), n // 2)), axis=1)
step = np.where(x < 0, 1.0, 4.0)
mixed = np.where(x % 2, 1.0, 4.0)
assert np.array_equal(np.sort((sign * step[:, None]).ravel()),
                      np.sort((sign * mixed[:, None]).ravel()))


def response(y):
    return y / (A + y)


def level(d):
    return 1 - A * (A + L) / ((A + L)**2 - d**2)


print("layout rms linear_edge response_edge_16px global_response")
for name, d in [("step", step), ("mixed", mixed)]:
    err = sign * d[:, None]
    raw = L + err
    curve = response(raw).mean(axis=1)
    assert np.allclose(curve, level(d), rtol=0, atol=1e-15)
    def edge(y):
        return y[n:n+16].mean() - y[n-16:n].mean()
    e = edge(curve)
    assert edge(raw) == 0
    assert abs(e - (level(4) - level(1) if name == "step" else 0)) < 1e-15
    print(name, *(f"{z:.8f}" for z in (np.sqrt(np.mean(err**2)), edge(raw), e, curve.mean())))
