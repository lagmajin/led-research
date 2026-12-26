"""Crop before/after a hypothetical 1-D Gaussian eye-scatter kernel."""
import math
import numpy as np
sigma=.25;low=1.1;high=1.3;intensity=100.;background=1.;width=high-low
phi=lambda z: .5*(1+math.erf(z/math.sqrt(2)))
def analytic(x):return intensity*(phi((high-x)/sigma)-phi((low-x)/sigma))
def midpoint(x,n):
 y=low+(np.arange(n)+.5)*width/n
 return intensity*width*np.exp(-.5*((x-y)/sigma)**2).mean()/(np.sqrt(2*np.pi)*sigma)
print('x_deg full_light_luminance crop_first_light_luminance full_total_luminance crop_total_luminance midpoint_n2048_abs_error')
for x in (0.,.5,.8,.9,1.):
 a=analytic(x);m=midpoint(x,2048)
 print(f'{x:.1f} {a:.9f} {0.:.9f} {background+a:.9f} {background:.9f} {abs(m-a):.12f}')
 assert abs(a-m)<1e-6 and a>0
# Average over viewport = independent nested 1-D midpoint quadrature.
xs=(np.arange(4096)+.5)*2/4096-1
full=np.array([analytic(float(x)) for x in xs]);avg=full.mean()
print(f'viewport_mean_added_luminance {avg:.9f} crop_first_mean_added_luminance {0.:.9f} viewport_mean_total_luminance {background+avg:.9f}')
assert avg>0
rng=np.random.default_rng(868686);n=200000;yy=rng.uniform(low,high,n);x=.9
v=intensity*width*np.exp(-.5*((x-yy)/sigma)**2)/(np.sqrt(2*np.pi)*sigma)
m=float(v.mean());se=float(v.std(ddof=1)/np.sqrt(n));a=analytic(x)
print(f'mc_seed 868686 samples {n} x_deg {x:.1f} estimate {m:.9f} stderr {se:.9f} analytic {a:.9f}')
assert abs(m-a)<5*se
print('checks passed')
