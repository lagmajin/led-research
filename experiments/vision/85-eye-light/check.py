"""Synthetic regularized glare kernel: finite uniform disk versus point.

The tangent-plane kernel is illustrative, not a measured ocular PSF.
"""
import numpy as np
seed=858585
rng=np.random.default_rng(seed)
a=np.deg2rad(1.0); Phi=1.0
print('radius_deg analytic_response point_response point_overestimate_percent grid_relative_error_percent')
for deg in (.1,.5,1.,2.,5.):
 R=np.deg2rad(deg)
 # A uniformly bright disk has density Phi/(pi*R**2) on the angular plane.
 exact=Phi/R**2*np.log1p((R/a)**2);point=Phi/a**2
 # Equal-area midpoint rule in u=r²/R² (equivalent to radial area sampling).
 N=262144;u=(np.arange(N)+.5)/N;mid=Phi*np.mean(1/(a*a+R*R*u))
 err=100*(mid/exact-1);print(f'{deg:.1f} {exact:.9f} {point:.9f} {100*(point/exact-1):.9f} {err:+.9f}')
 assert abs(mid/exact-1)<1e-8
R=np.deg2rad(2.);count=200000;u=rng.random(count);values=Phi/(a*a+R*R*u);estimate=values.mean();stderr=values.std(ddof=1)/np.sqrt(count);exact=Phi/R**2*np.log1p((R/a)**2)
print(f'mc_radius_deg 2.0 seed {seed} samples {count} estimate {estimate:.9f} stderr {stderr:.9f} analytic {exact:.9f}')
assert abs(estimate-exact)<5*stderr
print('point_over_disk_cost_ratio 1 to 262144 kernel evaluations; analytic_disk_evaluations 1; no runtime claim')
print('checks passed')
