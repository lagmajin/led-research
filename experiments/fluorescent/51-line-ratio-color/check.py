import numpy as np

# Synthetic 1 W radiant spectrum; not a measured lamp.
# CIE 1931 2-degree analytic approximation (Wyman et al., 2013), 360–830 nm, 1 nm.
np.random.seed(51)
lam = np.arange(360.0, 831.0)


def g(mu, lo, hi):
    sigma = np.where(lam < mu, lo, hi)
    return np.exp(-0.5 * ((lam - mu) / sigma) ** 2)


xbar = 1.056*g(599.8, 37.9, 31.0) + .362*g(442, 16, 26.7) - .065*g(501.1, 20.4, 26.2)
ybar = .821*g(568.8, 46.9, 40.5) + .286*g(530.9, 16.3, 31.1)
zbar = 1.217*g(437, 11.8, 36) + .681*g(459, 26, 13.8)
cmf = np.stack((xbar, ybar, zbar))


def normalize(s):
    return s / np.trapezoid(s, lam)


# Fixed broad phosphor (0.8 W) and two narrow Hg-like lines (0.2 W combined).
phosphor = normalize(.25*g(450, 22, 22) + .4*g(545, 25, 25) + .35*g(610, 30, 30))
green = normalize(g(546.1, .8, .8))
yellow = normalize(g(578.0, .8, .8))
basis = np.stack((phosphor, green, yellow))
basis_xyz = np.stack([np.trapezoid(s*cmf, lam, axis=1) for s in basis])

print('share_546 radiant_W luminous_lm x y delta_xy_from_half')
ref_xy = None
rows = []
for share in (.25, .5, .75):
    weight = np.array([.8, .2*share, .2*(1-share)])
    spectrum = weight @ basis
    xyz_full = np.trapezoid(spectrum*cmf, lam, axis=1)
    xyz_cached = weight @ basis_xyz
    assert np.allclose(xyz_full, xyz_cached, rtol=1e-14, atol=1e-14)
    power = np.trapezoid(spectrum, lam)
    assert abs(power-1) < 1e-12
    xy = xyz_full[:2]/xyz_full.sum()
    if share == .5:
        ref_xy = xy
    rows.append((share, power, 683*xyz_full[1], xy))
for share, power, flux, xy in rows:
    dxy = np.linalg.norm(xy-ref_xy)
    print(f'{share:.2f} {power:.6f} {flux:.6f} {xy[0]:.6f} {xy[1]:.6f} {dxy:.6f}')
assert abs(rows[0][2]-rows[2][2]) > 1.0
assert np.linalg.norm(rows[0][3]-rows[2][3]) > .001
print('assert: passed')
