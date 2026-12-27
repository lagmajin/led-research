"""Exact Poisson KL information versus a single spatially pooled count."""
import numpy as np

rng = np.random.default_rng(103)
x = np.arange(-12, 13, dtype=float)


def profile(offset):
    p = np.exp(-0.5 * (x - offset) ** 2)
    return p / p.sum()


def info(b, s):
    return np.sum((b + s) * np.log1p(s / b) - s)


signal = 15 * profile(0)
print("distance_px  resolved_nat  pooled_nat  retained_pct  mc_nat  mc_se")
values = []
for gap in (0, 1, 2, 3, 4, 6, 8):
    bg = 5 + 500 * profile(gap)
    full = info(bg, signal)
    pooled = info(bg.sum(), signal.sum())
    assert np.isclose(info(bg, 0.2 * bg), info(bg.sum(), 0.2 * bg.sum()))
    assert 0 < pooled < full
    weights = np.log1p(signal / bg)
    llr = rng.poisson(bg + signal, size=(32768, x.size)) @ weights - signal.sum()
    se = llr.std(ddof=1) / np.sqrt(llr.size)
    assert abs(full - llr.mean()) < 5 * se
    print(f"{gap:11d} {full:13.6f} {pooled:11.6f} {100*pooled/full:13.4f}"
          f" {llr.mean():7.4f} {se:7.4f}")
    values.append((full, pooled))
assert np.ptp(np.array(values)[:, 1]) < 1e-12
assert values[-1][0] > 20 * values[0][0]
