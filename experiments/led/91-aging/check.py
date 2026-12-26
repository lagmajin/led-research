"""US DOE I-35W Appendix B.2/B.3 lane means, in lx."""
import numpy as np

rng = np.random.default_rng(91)
rows = {
    'S': [[16.23,13.40,11.17,8.91,6.63], [14.66,12.35,10.15,8.44,6.11],
          [16.18,13.95,11.42,9.61,6.97], [16.28,13.01,10.54,8.24,6.10],
          [16.61,13.14,10.11,8.32,5.99], [16.34,13.44,10.31,7.87,5.41],
          [15.53,12.18,9.11,6.84,4.77]],
    'N': [[18.28,14.37,10.03,8.12,5.77], [16.17,12.68,9.51,7.19,5.10],
          [18.19,15.09,11.05,8.10,6.23], [16.43,13.10,10.00,7.37,5.38],
          [16.53,13.03,9.57,7.41,5.41], [16.87,13.10,9.97,7.18,4.78],
          [15.80,12.81,8.94,6.13,4.25]]
}


# Fit only the observed gains at 0, 2, 4. Hold out 1 and 3 for every method.
weights = np.array([
    [[.75, 0, .25], [.25, 0, .75]],
    [[.5, .5, 0], [0, .5, .5]],
    [[3/8, 6/8, -1/8], [-1/8, 6/8, 3/8]],
])
names = ["ends", "piecewise", "quadratic"]
held = [1, 3]


def predict(g):
    return weights @ g[::2]


hours = [3590, 4680, 7266, 9432, 12034, 13320]
errors = []
print("dir hours ends_max_pct piecewise_max_pct quadratic_max_pct")
for side, values in rows.items():
    x, *later = np.array(values)
    for h, y in zip(hours, later):
        g = y / x
        estimated = predict(g)
        diff = estimated - g[held]
        curvature = np.diff(g, n=2)
        np.testing.assert_allclose(diff[1], curvature[::2]/2, atol=1e-14)
        third = np.diff(g, n=3)
        np.testing.assert_allclose(diff[2], [[-3/8,-1/8],[1/8,3/8]] @ third, atol=1e-14)
        assert np.all(abs(diff[2]) <= .5*abs(third).max()+1e-14)
        e = 100*abs(diff/g[held])
        errors.append(e)
        print(side, h, *(f"{v:.5f}" for v in e.max(axis=1)))

err = np.stack(errors,axis=1).reshape(3, -1)
assert err.shape == (3,24)
print("method median_abs_pct p95_abs_pct max_abs_pct worse_than_ends")
for name, e in zip(names, err):
    print(name, *(f"{v:.5f}" for v in np.percentile(e,[50,95,100])),
          np.count_nonzero(e > err[0]+1e-10))
assert np.any(err[1] > err[0]) and np.any(err[2] > err[0])
for degree in range(4):
    for _ in range(50):
        g = 1 + np.polynomial.polynomial.polyval(
            np.arange(5)-2, rng.uniform(-.02,.02,degree+1))
        diff = predict(g)-g[held]
        if degree <= 1:
            assert np.max(abs(diff)) < 1e-14
        if degree <= 2:
            assert np.max(abs(diff[2])) < 1e-14
        if degree == 3:
            np.testing.assert_allclose(abs(diff[2]),.5*abs(np.diff(g,n=3)).max(),
                                       atol=1e-14,rtol=0)
