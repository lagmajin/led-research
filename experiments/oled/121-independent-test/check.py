"""Ideal analyzer: partially polarized OLED surrogate, not a measurement."""
import numpy as np

N=500000
rng=np.random.default_rng(121)
angles=np.deg2rad(np.array([0.,45.,90.]))
u=rng.uniform(0.,np.pi,N)
print('polarization angle_deg analytic_transmitted monte_carlo abs_error')
for p in (0.,.4,.8):
    for a in angles:
        expected=.5*(1+p*np.cos(2*a))
        # Integrate the unpolarized part by sampling a random field axis;
        # the polarized part is the ideal horizontal field axis.
        estimate=(1-p)*np.mean(np.cos(u-a)**2)+p*np.cos(a)**2
        error=abs(expected-estimate)
        print(f'{p:.1f} {np.rad2deg(a):.0f} {expected:.9f} {estimate:.9f} {error:.9f}')
        assert error<.003
        if a==angles[1]: assert abs(expected-.5)<1e-12
assert abs(.5*(1+.8)-.5)>.39
assert abs(.5*(1-.8)-.5)>.39
