"""US DOE I-35W Appendix B.2/B.3 lane means, in lx."""
import numpy as np

rng = np.random.default_rng(90)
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

# Endpoint gains only, with equal spacing in lane index.
j = np.arange(5)
t = j / 4
print("dir hours mean_max_pct linear_rms_pct linear_max_pct bound_pct")
errors = []
baseline = []
for side, values in rows.items():
    x, *later = np.array(values)
    for hours, y in zip([3590, 4680, 7266, 9432, 12034, 13320], later):
        left, right = y[0]/x[0], y[-1]/x[-1]
        pred = x*((1-t)*left+t*right)
        constant = x*((left+right)/2)
        assert np.allclose(pred[[0,4]], y[[0,4]])
        # Only score the three interior lanes.
        err = 100*(pred[1:4]/y[1:4]-1)
        ref = 100*(constant[1:4]/y[1:4]-1)
        # Bound from observed curvature, unavailable in a blind prediction.
        g = y/x
        m = abs(np.diff(g, n=2)).max()
        bound = 100*m*j[1:4]*(4-j[1:4])/(2*g[1:4])
        assert np.all(abs(err) <= bound+1e-12)
        errors.extend(abs(err))
        baseline.extend(abs(ref))
        print(f"{side} {hours} {abs(ref).max():.5f} {np.sqrt(np.mean(err**2)):.5f} "
              f"{abs(err).max():.5f} {bound.max():.5f}")

print("method median_abs_pct p95_abs_pct max_abs_pct")
for label, vector in [('mean', baseline), ('linear', errors)]:
    print(label, *(f"{v:.5f}" for v in np.percentile(vector, [50, 95, 100])))
assert np.max(errors)>5 and np.any(np.array(errors)>np.array(baseline))
# The barrier is tight for quadratic profiles and exact for affine ones.
for m in (0., .01, .04):
    a, b = rng.uniform(.7, 1.1, size=(2, 1000, 1))
    line = (1-t)*a+t*b
    g = line+m*j*(4-j)/2
    assert np.allclose(np.diff(g, n=2), -m, atol=1e-14, rtol=0)
    assert np.allclose(abs(g-line), m*j*(4-j)/2, atol=1e-14, rtol=0)
