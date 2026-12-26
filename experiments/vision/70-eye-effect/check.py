"""Two-channel independent/correlated Gaussian ideal observer (NumPy only)."""
import numpy as np
rng=np.random.default_rng(707070)
n=400000
print('rho theory_gain empirical_gain standard_error_approx')
for rho in [-.5,-.111111111111,0,.25,.5,.9]:
 z=rng.standard_normal((2,n));left=z[0];right=rho*z[0]+np.sqrt(1-rho*rho)*z[1]
 # Both eyes observe the same unit signal; average noise variance determines d'.
 noise=(left+right)/2
 theory=np.sqrt(2/(1+rho));estimated=1/noise.std(ddof=1)
 se=theory/np.sqrt(2*(n-1))
 assert abs(estimated-theory)<6*se
 print(f'{rho: .9f} {theory:.9f} {estimated:.9f} {se:.9f}')
print('rho_to_match_1.50',f'{2/1.50**2-1:.9f}')
for label,db,published in [('equal',3.72,1.53),('sample_size',3.54,1.50),('inverse_variance',3.35,1.47)]:
 ratio=10**(db/20)
 print('literature_aggregate',label,'dB',f'{db:.2f}','linear_from_dB',f'{ratio:.9f}','published_rounded',f'{published:.2f}')
 assert abs(ratio-published)<.006
print('seed 707070 samples',n,'assert: passed')
