"""Normal-incidence, incoherent fused-silica slab and photon Monte Carlo."""
import numpy as np

B=np.array([.6961663,.4079426,.8974794]);C=np.array([.0684043**2,.1162414**2,9.896161**2])
def index(nm):
 u=nm/1000.;return np.sqrt(1+np.sum(B*u*u/(u*u-C)))
print('wavelength_nm refractive_index one_surface_R infinite_slab_T')
for nm in (400.,550.,700.):
 n=index(nm);r=((n-1)/(n+1))**2;t=(1-r)/(1+r)
 print(f'{nm:.0f} {n:.9f} {r:.9f} {t:.9f}')
n=index(550.);R=((n-1)/(n+1))**2;expected=(1-R)/(1+R)
rng=np.random.default_rng(119);N=1000000;inside=rng.random(N)>=R;back=np.ones(N,dtype=bool);transmitted=np.zeros(N,dtype=bool)
for j in range(32):
 exits=inside&(rng.random(N)>=R);transmitted|=exits&back;inside&=~exits;back=np.where(inside,~back,back)
observed=transmitted.mean();print('seed',119,'photons',N,'mc_transmission',observed,'analytic',expected,'abs_error',abs(observed-expected),'remaining',inside.sum())
assert abs(observed-expected)<.002 and inside.sum()==0
