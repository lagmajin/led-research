"""US DOE I-35W Appendix B.2/B.3 lane means, in lx."""
import numpy as np

rng = np.random.default_rng(89)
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
print('dir hours sum_max_pct optimum_gain optimal_rms_pct optimal_max_pct rounding_floor_pct')
for side, values in rows.items():
    x, *later = np.array(values)
    for hours, y in zip([3590,4680,7266,9432,12034,13320], later):
        q = x/y
        lo, hi = q.min(), q.max()
        a = 2/(hi+lo)
        err = a*q-1
        peak = (hi-lo)/(hi+lo)
        pooled = np.abs(y.sum()/x.sum()*q-1).max()
        u = ((x-.005)/(y+.005)).max()
        v = ((x+.005)/(y-.005)).min()
        floor = max(0., (u-v)/(u+v))
        assert np.isclose(err.max(), peak) and np.isclose(err.min(), -peak)
        assert floor <= peak <= pooled+1e-13
        tests = rng.uniform(0, 2, (4096,1))
        assert (abs(tests*q-1).max(axis=1) >= peak-1e-13).all()
        if hours == 13320:
            assert floor > .08
        print(f'{side} {hours} {100*pooled:.5f} {a:.7f} '
              f'{100*np.sqrt(np.mean(err**2)):.5f} {100*peak:.5f} {100*floor:.5f}')
