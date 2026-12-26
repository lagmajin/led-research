"""Unbiased uniform-vs-semicircle sampling for emitting/absorbing tube width."""
import numpy as np
rng=np.random.default_rng(790079);n=262144
# x distribution of uniform disk area is p(x) = 2 sqrt(1-x^2)/pi.
xu=rng.uniform(-1,1,n);xq=np.sqrt(rng.random(n))*np.cos(2*np.pi*rng.random(n));pq=2/np.pi*np.sqrt(np.maximum(1-xq*xq,0))
assert np.all(pq>0)
t=np.linspace(-np.pi/2,np.pi/2,524289);c=np.maximum(np.cos(t),0)
print('tau reference_integral uniform_mean semicircle_mean uniform_var semicircle_var var_ratio_semi_over_uniform combined_z')
for tau in (.1,1.,10.):
 L=lambda x:-np.expm1(-tau*np.sqrt(np.maximum(0,1-x*x)))
 f=-np.expm1(-tau*c);I=np.trapezoid(f*c,t);vu=2*np.trapezoid(f*f*c,t)-I*I;vq=np.pi/2*np.trapezoid(f*f,t)-I*I
 u=2*L(xu);q=L(xq)/pq;mu=u.mean();mq=q.mean();V_u=u.var(ddof=1);V_q=q.var(ddof=1);z=abs(mu-mq)/np.sqrt((V_u+V_q)/n)
 print(f'{tau:.1f} {I:.9f} {mu:.9f} {mq:.9f} {V_u:.9f} {V_q:.9f} {V_q/V_u:.9f} {z:.9f}');print('equal_variance_trial_sample_count',tau,'uniform',n,'semicircle',int(np.ceil(n*V_q/V_u)))
 assert abs(mu-I)<5*np.sqrt(vu/n) and abs(mq-I)<5*np.sqrt(vq/n) and z<5
 assert abs(V_u-vu)<max(.05*vu,1e-7) and abs(V_q-vq)<max(.05*vq,1e-7)
 if tau==.1: assert vq<vu*.01
 if tau==10.: assert vq>vu
print('seed',790079,'samples_each',n,'uniform_random_scalars',n,'semicircle_random_scalars',2*n,'assert: passed')
