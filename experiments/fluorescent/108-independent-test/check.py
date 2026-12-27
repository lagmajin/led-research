"""Two first-order phosphor channels under a rectangular pulse."""

import numpy as np

period = 0.010
duty = 0.25
on = period * duty
taus = np.array([0.001, 0.010])
eta = np.array([0.5, 0.5])
a = np.exp(-on / taus)
b = np.exp(-(period - on) / taus)
peak = eta * (1 - a) / (1 - a * b)
base = peak * b


def value(t):
    t = np.asarray(t)
    return np.where(
        t[..., None] < on,
        eta + (base - eta) * np.exp(-t[..., None] / taus),
        peak * np.exp(-(t[..., None] - on) / taus),
    )


def integrate(t0, t1):
    def primitive(t):
        if t <= on:
            return eta * t + (base - eta) * taus * (-np.expm1(-t / taus))
        first = eta * on + (base - eta) * taus * (-np.expm1(-on / taus))
        return first + peak * taus * (1 - np.exp(-(t - on) / taus))

    return (primitive(t1) - primitive(t0)) / (t1 - t0)


print("start_ms end_ms fast_W slow_W slow_fraction scalar_error_pp")
for lo, hi in [
    (0, 0.001),
    (0.001, 0.0025),
    (0.0025, 0.004),
    (0.004, 0.006),
    (0.006, 0.01),
    (0, 0.01),
]:
    exact = integrate(lo, hi)
    t = lo + (np.arange(100000) + 0.5) * (hi - lo) / 100000
    numeric = value(t).mean(axis=0)
    assert np.allclose(exact, numeric, atol=1e-10)
    frac = exact[1] / sum(exact)
    print(
        f"{lo * 1000:.1f} {hi * 1000:.1f} {exact[0]:.8f} {exact[1]:.8f} {frac:.8f} {100 * (0.5 - frac):+.5f}"
    )
assert np.allclose(integrate(0, period), eta * duty, atol=1e-14)
assert abs(integrate(0.004, 0.006)[1] / sum(integrate(0.004, 0.006)) - 0.5) > 0.25
