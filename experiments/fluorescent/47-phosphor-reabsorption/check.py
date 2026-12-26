import numpy as np

# Single wavelength energy bookkeeping, idealized homogeneous independent cycles.
h=6.62607015e-34; c=299792458.0
lam_exc=254e-9; lam_em=550e-9; source=1e12
eta0=.9; eta=.8
E_exc=h*c/lam_exc; E_em=h*c/lam_em
print('exc_nm=254 em_nm=550 incident_photons_s=1e12 eta_initial=0.9 eta_reemit=0.8')
print('r escape_fraction output_photons_s optical_W heat_W neglect_error_pct')
for r in [0,.1,.3,.6,.9]:
    escape=(1-r)/(1-r*eta)
    # independent finite photon-flow recursion, 200 cycles
    active=source*eta0; escaped=0.; local_heat=source*(E_exc-eta0*E_em)
    for _ in range(200):
        escaped+=(1-r)*active
        local_heat+=r*(1-eta)*active*E_em
        active*=r*eta
    analytical=source*eta0*escape
    output=analytical*E_em
    heat=source*E_exc-output
    err=100*(1/escape-1)
    assert np.isclose(escaped,analytical,rtol=1e-12)
    assert np.isclose(local_heat,heat,rtol=1e-12)
    print(f'{r:.1f} {escape:.6f} {analytical:.6e} {output:.6e} {heat:.6e} {err:.3f}')
assert np.isclose((1-.6)/(1-.6*eta),.4/.52)
assert (1-.9)/(1-.9*eta)<1
print('assert: passed')
