"""One-dimensional diffuse cavity energy balance and photon check."""
import numpy as np

N=300000;rng=np.random.default_rng(122)
cases=[('no_reflection',0.,.70,0.80),('nominal',.20,.70,.80),('reflective',.60,.30,.80),('near_closed',.95,.04,.95)]
print('case R T backing exact_escape one_pass_error_pct expected_hits mc_escape mc_upper_abs mc_back_abs unfinished')
for name,R,T,rho in cases:
 A=1.-R-T;den=1.-R*rho;exact=T/den;upper=A/den;back=R*(1-rho)/den;hits=1/den
 assert min(R,T,A,rho,1-rho)>=0 and abs(exact+upper+back-1)<1e-12
 active=np.ones(N,dtype=bool);escaped=np.zeros(N,dtype=bool);abs_upper=np.zeros(N,dtype=bool);abs_back=np.zeros(N,dtype=bool)
 for _ in range(512):
  u=rng.random(N);e=active&(u<T);a=active&(u>=T)&(u<T+A);reflect=active&~(e|a)
  escaped|=e;abs_upper|=a;v=rng.random(N);b=reflect&(v>=rho);abs_back|=b;active=reflect&~b
  if not active.any():break
 observed=escaped.mean();se=np.sqrt(exact*(1-exact)/N)
 print(f'{name} {R:.2f} {T:.2f} {rho:.2f} {exact:.9f} {(T/exact-1)*100:+.9f} {hits:.9f} {observed:.9f} {abs_upper.mean():.9f} {abs_back.mean():.9f} {active.sum()}')
 assert active.sum()==0 and abs(observed-exact)<6*max(se,1e-8)
 assert abs(escaped.mean()+abs_upper.mean()+abs_back.mean()-1)<1e-12
