"""Paired lamps, fixed angular distribution, spatial residual of flux pooling."""
import numpy as np

rng = np.random.default_rng(88)
x = np.linspace(-6, 6, 121)
y = np.linspace(-3, 3, 61)
X, Y = np.meshgrid(x, y)
# Lambertian, downward, horizontal receiver. K has units lx/lm.
for hours, clean, dirty in [(5000, [15227, 15245], [14520, 14670]),
                            (20300, [13194, 15653], [11341, 13975])]:
    c, d = np.array(clean, float), np.array(dirty, float)
    t = d / c
    pooled = d.sum() / c.sum()
    print("h height_m pooled_ratio rms_pct p95_abs_pct max_abs_pct bound_pct")
    for h in [2., 4., 8.]:
        k = h*h / (np.pi*((X[..., None]-np.array([-3., 3.]))**2+Y[..., None]**2+h*h)**2)
        exact = k @ d
        base = k @ c
        approx = pooled * base
        err = 100*(approx-exact)/exact
        delta = d[0]-pooled*c[0]
        restored = approx + delta*(k[..., 0]-k[..., 1])
        bound = 100*np.max(np.abs(pooled/t-1))
        peak = np.abs(err).max()
        assert np.isclose((pooled*c).sum(), d.sum())
        assert np.allclose(restored, exact, rtol=1e-13, atol=0)
        assert np.max(np.abs(err[:, 60])) < 1e-10 and 0 < peak <= bound+1e-12
        assert np.allclose(k@c, k[:, ::-1]@c[::-1])
        print(f'{hours} {h:.0f} {pooled:.9f} {np.sqrt(np.mean(err**2)):.6f} '
              f'{np.percentile(abs(err),95):.6f} {peak:.6f} {bound:.6f}')
    if hours == 20300:
        assert peak > .5
    # Also test arbitrary nonnegative transport, including shadowed receivers.
    K = rng.random((4096,2))
    K[:2] = np.eye(2)
    assert np.isclose(np.max(100*abs(pooled*(K@c)/(K@d)-1)), bound)
