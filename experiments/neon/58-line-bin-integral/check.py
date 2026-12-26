import numpy as np

# Hypothetical single broadened line. Uniform frequency density must be
# transformed by |d nu / d lambda| = c/lambda**2.
c=299792458.0
lam=np.linspace(400.,900.,100001)
nu0=c/(600e-9)
trap=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
print('sigma_nu_over_nu total_W exact_red_fraction naive_red_fraction naive_red_error_pct')
for frac in [0.005,0.02,0.05,0.10]:
    nu=c/(lam*1e-9)
    profile=np.exp(-.5*((nu/nu0-1)/frac)**2)
    exact=profile*c/(lam*1e-9)**2*1e-9
    naive=profile
    exact/=trap(exact,lam)
    naive/=trap(naive,lam)
    red=lam>=600
    er=trap(exact[red],lam[red]);nr=trap(naive[red],lam[red])
    print(f'{frac:.3f} {trap(exact,lam):.6f} {er:.6f} {nr:.6f} {100*(nr/er-1):+.4f}')
    # Change of variable identity evaluated independently on frequency grid.
    ordered=nu[::-1]; ref=trap(profile[::-1],ordered)
    assert np.isclose(ref,trap(profile*c/(lam*1e-9)**2*1e-9,lam),rtol=2e-9)
    assert np.isclose(trap(exact,lam),1)
    assert nr>er
print('assert: passed')
