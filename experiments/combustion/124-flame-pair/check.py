"""Direct illuminance in lux on a plane facing two isotropic 1 cd flames."""
import numpy as np

a = 0.05  # m, half spacing
rng = np.random.default_rng(124)
theta = rng.uniform(0, 2*np.pi, 100000)
r = np.sqrt(rng.random(theta.size))
x, y = r*np.cos(theta), r*np.sin(theta)  # units of plane distance


def error(d, u, v):
    def lux(offset):
        delta = np.stack([u*d-offset, v*d, np.full_like(u, d)], axis=-1)
        distance = np.linalg.norm(delta, axis=-1)
        return (d/distance) / distance**2
    return 2*lux(0)/(lux(-a)+lux(a)) - 1


print("d_m center_pct edge_x_pct disk_abs_p95_pct disk_sample_max_abs_pct")
for d in (.1, .2, .5, 1., 2.):
    center = error(d, np.array(0.), np.array(0.))
    edge = error(d, np.array(1.), np.array(0.))
    sample = np.abs(error(d, x, y))
    assert abs(center - ((1+(a/d)**2)**1.5 - 1)) < 1e-14
    assert edge < 0 < center
    print(f"{d:.2f} {100*center:.6f} {100*edge:.6f} "
          f"{100*np.quantile(sample,.95):.6f} {100*sample.max():.6f}")

limit = a/np.sqrt(1.01**(2/3)-1)
assert np.isclose(error(limit, np.array(0.), np.array(0.)), .01)
print(f"1% center threshold_m {limit:.8f}")
