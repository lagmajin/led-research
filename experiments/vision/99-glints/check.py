"""Downsampled glint versus a broader highlight, using the neutral shop shoulder."""

import numpy as np


def tone(x):
    y = np.log1p(2.1 * x)
    return y / (1.32 + y)


def response(y):
    return y / (0.2 + y)


rng = np.random.default_rng(9901)
background, excess, broad = 0.05, 0.45, 0.28
n = 9
baseline = response(tone(broad))
print("broad", f"{baseline:.9f}")
print("pixels  average_first  tone_first  delta_vs_broad  tone_first_limit")
deltas = []
for k in range(1, n + 1):
    p = k / n
    glint = np.full(n, background)
    glint[:k] += excess / p
    rng.shuffle(glint)
    a = response(tone(glint.mean()))
    b = response(tone(glint).mean())
    analytic = response(tone(background) + p * (tone(background + excess / p) - tone(background)))
    limit = response(tone(background) + p * (1 - tone(background)))
    assert abs(b - analytic) < 2e-15
    assert np.isclose(a, response(tone(background + excess)), rtol=0, atol=2e-15)
    assert a > baseline and b < limit and b <= a + 2e-15
    deltas.append(b - baseline)
    print(f"{k:6}  {a:.9f}    {b:.9f}   {b-baseline:+.9f}     {limit:.9f}")

assert np.all(np.diff(deltas) > 0)
assert deltas[3] < 0 < deltas[4] and abs(deltas[-1] + baseline - a) < 2e-15
critical = (tone(broad) - tone(background)) / (1 - tone(background))
print("minimum_area_bound", f"{critical:.9f}")
assert 1 / n < critical < 2 / n
