"""Equal-flux concentric OLED nonuniformity; analytic and midpoint quadrature."""
import numpy as np

R = 1.0                 # m, illustrative radius
L0 = 1.0                # cd / m²
a = 0.6                 # dimensionless, synthetic nonuniformity
ri = R / np.sqrt(2.0)   # half the total area
N = 200_000

def irradiance_uniform(radius, h):
    return np.pi * L0 * radius**2 / (h*h + radius*radius)

def integral_midpoint(r0, r1, h, luminosity):
    dr = (r1-r0)/N
    r = r0 + (np.arange(N) + .5)*dr
    return float(np.sum(2*np.pi*luminosity*h*h*r/(h*h+r*r)**2)*dr)

area_weight = (1+a)*ri**2 + (1-a)*(R**2-ri**2)
print('equal_flux_area_ratio', f'{area_weight/R**2:.12f}')
assert np.isclose(area_weight, R**2, atol=1e-14)
print('h_over_R uniform_lx nonuniform_lx error_vs_uniform_pct point_lx point_over_uniform max_numeric_error')
for h in R*np.array([.25,.5,1.,2.,4.,10.]):
    uniform = irradiance_uniform(R,h)
    inner = irradiance_uniform(ri,h)
    nonuniform = (1-a)*uniform + 2*a*inner
    point = np.pi*L0*R**2/(h*h)
    numeric = integral_midpoint(0,ri,h,L0*(1+a))+integral_midpoint(ri,R,h,L0*(1-a))
    rel = (nonuniform/uniform-1)*100
    formula = 100*a*R*R/(2*h*h+R*R)
    err = abs(numeric-nonuniform)
    print(f'{h/R:8.2f} {uniform:.9f} {nonuniform:.9f} {rel:.9f} {point:.9f} {point/uniform:.9f} {err:.3e}')
    assert np.isclose(rel,formula,rtol=1e-13,atol=1e-12)
    assert err < 2e-10
    assert point > uniform
