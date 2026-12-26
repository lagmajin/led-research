import numpy as np

# Illustrative, normalized line profile in wavelength offsets x [nm],
# gamma = gamma_ref * p / p_ref. No line self-absorption.
W = .2
p_ref = 1.0  # bar
gamma_ref = .1 # nm at p_ref (hypothetical)
x = np.linspace(-W, W, 200001)
trap = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
print('window_halfwidth_nm=%.3f gamma_ref_nm=%.3f p_ref_bar=%.1f' % (W,gamma_ref,p_ref))
print('p_bar gamma_nm lorentz_analytic lorentz_numerical gaussian_same_fwhm delta_approx_error_pct')
for p in [.1,.25,.5,1.,2.,4.]:
    gamma=gamma_ref*p/p_ref
    lorentz=gamma/(np.pi*(x*x+gamma*gamma))
    sigma=gamma / np.sqrt(2*np.log(2))
    gauss=np.exp(-0.5*(x/sigma)**2)/(np.sqrt(2*np.pi)*sigma)
    exact=2/np.pi*np.arctan(W/gamma)
    numerical=trap(lorentz,x)
    gaussian=trap(gauss,x)
    error=100*(1/exact-1)
    assert abs(exact-numerical)<1e-9
    assert gaussian > exact and 0 < exact < 1
    print(f'{p:5.2f} {gamma:8.4f} {exact:16.8f} {numerical:18.8f} {gaussian:19.8f} {error:22.3f}')
# The window captures exactly half of normalized Lorentz power when gamma=W.
assert abs(2/np.pi*np.arctan(W/W)-.5)<1e-15
print('assert: passed')
