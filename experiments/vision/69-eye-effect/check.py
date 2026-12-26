"""Photon-count ideal observer; reproducible illustrative Monte Carlo."""
import numpy as np
rng=np.random.default_rng(696969)
trials=200000
contrast=.1
print('B S signal theory_sd empirical_sd theory_d empirical_d ratio_d')
for B in (25,100,400,1600):
 S=contrast*B
 bg=rng.poisson(B,size=trials); target=rng.poisson(B+S,size=trials)
 diff=target-bg; sd=np.sqrt(2*B+S); empirical_sd=diff.std(ddof=1)
 d=S/sd; empirical_d=diff.mean()/empirical_sd
 assert abs(empirical_sd/sd-1)<.01
 assert abs(diff.mean()-S)<5*sd/np.sqrt(trials)
 print(f'{B:4d} {S:7.2f} {sd:10.6f} {empirical_sd:10.6f} {d:10.6f} {empirical_d:10.6f} {empirical_d/d:10.6f}')
print('threshold_k3 B exact_contrast approximation relative_error_percent')
for B in (25,100,400,1600):
 k=3.; exact=(k*k+np.sqrt(k**4+8*k*k*B))/(2*B); approx=k*np.sqrt(2/B)
 assert np.isclose(exact*B/np.sqrt((2+exact)*B),k)
 print(f'{B:4d} {exact:.9f} {approx:.9f} {100*(approx/exact-1):.6f}')
B=400.;S=.1*B
print('veil B increment difference_sd snr')
for V in (0,100,400,1600):
 sd=np.sqrt(2*(B+V)+S); d=S/sd
 x=rng.poisson(B+V,size=trials); y=rng.poisson(B+V+S,size=trials); delta=y-x
 assert abs(delta.std(ddof=1)/sd-1)<.01
 assert abs(delta.mean()-S)<5*sd/np.sqrt(trials)
 print(f'{V:4d} {B:6.1f} {S:7.1f} {sd:12.6f} {d:10.6f}')
print('trials',trials,'seed',696969,'assert: passed')
