"""Conditional splitting at fixed abstract work; numpy-only."""
import numpy as np
p=.02;q=.01;c0=1.;c1=.2;budget=120000.;replicates=96;rng=np.random.default_rng(123)
between=p*(1-p);within=p*(1-q)/q
print('splits camera_samples cost_units expected analytic_rmse mc_mean mc_rmse')
for k in (1,2,4,8,16):
 N=int(budget/(c0+k*c1));cost=N*(c0+k*c1);expected=p;analytic=np.sqrt((between+within/k)/N);est=[]
 for _ in range(replicates):
  active=int(rng.binomial(N,p));hits=rng.binomial(k,q,size=active);est.append(hits.sum()/(N*k*q))
 est=np.array(est);mean=float(est.mean());rmse=float(np.sqrt(np.mean((est-expected)**2)))
 print(f'{k:2d} {N:6d} {cost:.1f} {expected:.9f} {analytic:.9f} {mean:.9f} {rmse:.9f}')
 assert abs(mean-expected)<4*analytic/np.sqrt(replicates)
 assert .65<rmse/analytic<1.45
