"""Bin-integrated emission is insufficient when a material varies inside a bin."""
from pathlib import Path
from math import erf, sqrt
import numpy as np

cmf_data = np.loadtxt(Path(__file__).with_name('CIE_xyz_1931_2deg.csv'), delimiter=',')
line = np.array([585.2488, 640.2248])  # Ne I wavelengths, NIST ASD
power = np.array([0.4, 0.6])  # illustrative radiant powers in W, not measured
sigma = 0.03  # nm, illustrative shared standard deviation
notch_width = 0.10  # nm, illustrative standard deviation

def cmf(x):
    return np.array([np.interp(x, cmf_data[:, 0], cmf_data[:, j]) for j in (1, 2, 3)]).T

def reflectance(x, center):
    return 0.5 - 0.45*np.exp(-0.5*((x-center)/notch_width)**2)

def gaussian(x):
    return np.exp(-0.5*((x[:, None]-line)/sigma)**2) @ power / (sqrt(2*np.pi)*sigma)

def areas(edges):
    out = np.zeros(len(edges)-1)
    for l, p in zip(line, power):
        f = np.array([erf((v-l)/(sqrt(2)*sigma)) for v in edges])
        out += p*0.5*np.diff(f)
    return out

def calc_grid(step, center):
    edges = np.arange(580, 645+step/2, step)
    centers = (edges[:-1]+edges[1:])/2
    a = areas(edges)
    return a.sum(), np.sum((a*reflectance(centers, center))[:, None]*cmf(centers),axis=0)

def reference(center, step=0.001):
    x = np.arange(580, 645+step/2, step)
    return np.trapezoid((gaussian(x)*reflectance(x, center))[:,None]*cmf(x),x,axis=0)

def xy(v): return v[:2]/v.sum()

print('phase_nm spacing_nm bins flux_W reflected_Y_lm relative_Y_error_pct delta_xy')
for c in [585.0488, 585.2488, 585.4488]:
    ref = reference(c)
    for step in [1.0, 0.1, 0.02]:
        flux, val = calc_grid(step, c)
        print(f'{c:.4f} {step:.2f} {round(65/step)} {flux:.9f} {683*val[1]:.9f} {100*(val[1]/ref[1]-1):+.9f} {np.linalg.norm(xy(val)-xy(ref)):.9f}')
        assert abs(flux-power.sum()) < 1e-12
        if c == 585.2488 and step == 1.0: assert abs(val[1]/ref[1]-1)>0.2
        if step == 0.02: assert abs(val[1]/ref[1]-1)<0.005
    print(f'reference {c:.4f} reflected_Y_lm {683*ref[1]:.9f} x {xy(ref)[0]:.9f} y {xy(ref)[1]:.9f}')
a = reference(585.2488, 0.001)
b = reference(585.2488, 0.0005)
print(f'reference_refinement_max_abs_XYZ {np.max(np.abs(a-b)):.12e}')
assert np.max(np.abs(a-b)) < 1e-8
print('assert: passed')
