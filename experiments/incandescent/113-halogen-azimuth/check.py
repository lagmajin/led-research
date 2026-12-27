"""Idealized azimuth-dependent halogen spotlight; output is not a fitted lamp."""
import numpy as np

half = np.deg2rad(13.5)
power = np.log(.5) / np.log(np.cos(half))
a = .8
angles = np.deg2rad([0., 6.75, 13.5, 27., 45.])
base = np.cos(angles) ** power
plus = base * (1 + a*np.sin(angles))
minus = base * (1 - a*np.sin(angles))
print('theta_deg average relative_I_phi0 relative_I_phi180 error_phi0_percent error_phi180_percent')
for t, b, p, m in zip(np.rad2deg(angles),base,plus,minus):
    print(f'{t:5.2f} {b:.9f} {p:.9f} {m:.9f} {(p/b-1)*100:+.6f} {(m/b-1)*100:+.6f}')
phi = np.linspace(0, 2*np.pi, 1000, endpoint=False)
avg = np.mean(base[:,None]*(1+a*np.sin(angles[:,None])*np.cos(phi)),axis=1)
print('azimuth_average_max_abs_error', np.max(np.abs(avg-base)))
print('full_beam_deg', 2*np.rad2deg(half))
assert np.allclose(avg,base,atol=1e-14)
assert np.isclose(base[2],.5)
assert np.isclose(plus[2]/base[2]-1,.8*np.sin(half))
