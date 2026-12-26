"""Two-level synthetic HDR highlights and identifiability after saturation."""
import numpy as np

rng = np.random.default_rng(101)
n = 1_000_000
bg, cap, top = 10.0, 100.0, 10_000.0
print("area_pct    true_A   clipped_A  R_true    R_clip   bias_pct   max_H_5pct")
for m in (0, 100, 1000, 10000, 50000):
    p = m / n
    hdr = np.full(n, bg)
    hdr[rng.choice(n, m, replace=False)] = top
    low = np.minimum(hdr, cap)
    a, b = hdr.mean(), low.mean()
    assert np.array_equal(np.minimum(low, cap), np.minimum(hdr, cap))
    assert np.isclose(a - b, p * (top - cap))
    r, s = bg / (bg + a), bg / (bg + b)
    bias = s / r - 1
    assert np.isclose(bias, p * (top - cap) / (bg + b))
    h = cap + 0.05 * (bg + b) / p if p else np.inf
    if p:
        assert np.isclose(s / (bg / (bg + b + p * (h - cap))), 1.05)
        assert (top <= h) == (bias <= 0.05)
    print(f"{100*p:8.2f} {a:9.3f} {b:10.3f} {r:9.6f} {s:9.6f} {100*bias:10.4f} {h:12.1f}")

# Critical area solving p*(top-cap)/(2*bg+p*(cap-bg)) = 0.05.
critical = 0.05 * 2 * bg / ((top - cap) - 0.05 * (cap - bg))
assert 100 < critical * n < 101.1
print(f"critical area % {100*critical:.8f}")
