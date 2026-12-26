import numpy as np

# Planck spectral radiance, SI; only relative band integrals are compared.
np.random.seed(52)
h = 6.62607015e-34
c = 299792458.0
k = 1.380649e-23
w = np.arange(380., 781.)
lam = w * 1e-9
bands = [(380, 500), (500, 600), (600, 780)]

def spectrum(t):
    return 2*h*c*c / (lam**5 * np.expm1(h*c/(lam*k*t)))

def integrals(t):
    s = spectrum(t)
    return np.array([np.trapezoid(s[(w>=a)&(w<=b)], lam[(w>=a)&(w<=b)]) for a,b in bands])

ref = integrals(3000.)
print('T_K blue_fraction green_fraction red_fraction blue_rel_3000 green_rel_3000 red_rel_3000 grey_max_band_error_pct')
for t in [2400., 2700., 3000.]:
    v=integrals(t); frac=v/v.sum(); rel=v/ref
    grey=ref*(v.sum()/ref.sum())
    err=100*np.max(np.abs(grey/v-1))
    print(f'{t:.0f} {frac[0]:.6f} {frac[1]:.6f} {frac[2]:.6f} {rel[0]:.6f} {rel[1]:.6f} {rel[2]:.6f} {err:.4f}')
    assert np.isclose(v.sum(),np.trapezoid(spectrum(t),lam),rtol=1e-13)
    assert np.all(v>0)
print('LOG-LINEAR INTERPOLATION from precomputed 2400/2700/3000 K band integrals')
for t in [2550.,2850.]:
    lo=2400. if t<2700 else 2700.
    hi=lo+300.
    approx=np.sqrt(integrals(lo)*integrals(hi))
    true=integrals(t)
    print(f'{t:.0f} max_relative_error_pct={100*np.max(np.abs(approx/true-1)):.6f}')
    assert np.max(np.abs(approx/true-1))<0.05
assert integrals(2400.)[0]/integrals(2400.).sum() < ref[0]/ref.sum()
print('assert: passed')
