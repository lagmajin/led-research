"""Temporal covariance and a hypothetical linear visual integrator (NumPy only)."""
import numpy as np
rng=np.random.default_rng(797979);trials=60000; counts=(1,4,16,64); correlations=(0.,.5,.9,1.)
def factor(n,r):
 k=np.arange(1,n,dtype=float);return (n+2*np.sum((n-k)*r**k))/(n*n)
print('rho frames variance_theory effective_frames empirical_variance relative_error_pct')
for rho in correlations:
 state=rng.standard_normal(trials);s=np.zeros(trials)
 for n in range(1,65):
  if n>1:state=rho*state+np.sqrt(1-rho*rho)*rng.standard_normal(trials)
  s+=state
  if n in counts:
   expected=factor(n,rho);estimated=np.var(s/n,ddof=1);rel=100*(estimated/expected-1);assert abs(np.mean(s/n))<5*np.sqrt(expected/trials);print(f'{rho:.1f} {n:2d} {expected:.9f} {1/expected:.9f} {estimated:.9f} {rel:+.6f}');assert abs(rel)<3.0
  if rho==0:assert abs(factor(n,rho)-1/n)<1e-14
  if rho==1:assert abs(factor(n,rho)-1)<1e-14
# Exact identity for independent unit-variance innovations via covariance matrix.
for rho in (0.,.5,.9,1.):
 n=16; idx=np.arange(n); cov=rho**np.abs(idx[:,None]-idx[None,:]);assert np.allclose(cov.sum()/n**2,factor(n,rho),atol=1e-14)
target=1/16; per_frame=int(np.ceil(factor(16,.9)/target));print('target_variance',f'{target:.9f}','rho_0_samples_per_frame',1,'rho_0_total_samples',16,'rho_09_samples_per_frame',per_frame,'rho_09_total_samples',16*per_frame,'variance_with_m',f'{factor(16,.9)/per_frame:.9f}');assert per_frame==10 and factor(16,.9)/per_frame<=target and factor(16,.9)/(per_frame-1)>target
print('seed 797979 trials',trials,'mean_is_unbiased correlation_controls_variance: passed')
