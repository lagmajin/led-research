"""Parallel infinite strips with a centered non-emissive gap; units are SI."""
import numpy as np

R=.3; gap=.15*R; L=1.; nodes=300000
x=(np.arange(nodes)+.5)*(2*R/nodes)-R;dx=2*R/nodes
print('h_over_R uniform_lx gap_lx relative_percent numerical_error_lx')
for ratio in (.1,.25,.5,1.,2.,10.):
    h=ratio*R
    uniform=np.pi*L*R/np.sqrt(h*h+R*R)
    gapped=np.pi*L/(1-gap/R)*(R/np.sqrt(h*h+R*R)-gap/np.sqrt(h*h+gap*gap))
    density=np.where(np.abs(x)>=gap,L/(1-gap/R),0.)
    numeric=np.sum(density*np.pi*h*h/(2*(h*h+x*x)**1.5))*dx
    error=abs(numeric-gapped)
    print(f'{ratio:6.2f} {uniform:.9f} {gapped:.9f} {(gapped/uniform-1)*100:+.9f} {error:.3e}')
    assert error<2e-9
    assert gapped<uniform
assert abs((2*(R-gap))*(L/(1-gap/R))-2*R*L)<1e-14
print('emitted_flux_per_unit_length_ratio',1.0)
