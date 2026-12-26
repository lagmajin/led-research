"""Two luminance error distributions, equal mean and RMS, fixed adaptation."""
import numpy as np

rng = np.random.default_rng(93)
L = 10.0
print("A pattern mean rms response_bias response_rmse linear_rmse")
for a in (1., 10., 100.):
    rmse = []
    for label, lo, hi, n in (("paired", -3., 3., 50), ("spike", -1., 9., 10)):
        e = rng.permutation(np.repeat([lo, hi], [100 - n, n]))
        assert np.isclose(e.mean(), 0.) and np.isclose(np.mean(e**2), 9.)
        y = L + e
        delta = y / (a + y) - L / (a + L)
        exact = a * e / ((a + L) * (a + y))
        bias = -a / (a + L)**2 * np.mean(e**2 / (a + y))
        assert np.allclose(exact, delta, atol=1e-15, rtol=0.)
        assert np.isclose(bias, delta.mean()) and bias < 0
        rmse.append(np.sqrt(np.mean(delta**2)))
        print(f"{a:3.0f} {label:6} {y.mean():.1f} {np.std(y):.1f} "
              f"{bias:.8f} {rmse[-1]:.8f} {3*a/(a+L)**2:.8f}")
    assert rmse[0] > rmse[1]
