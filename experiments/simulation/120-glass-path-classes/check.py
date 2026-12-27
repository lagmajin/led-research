"""Path-class counterexample with a lossless incoherent parallel slab."""
import numpy as np

N=1000000; rng=np.random.default_rng(120); n=1.46
R=((n-1)/(n+1))**2;T=(1-R)/(1+R)
# Each camera path either transmits through the slab or exits backwards.
inside=rng.random(N)>=R; towards_out=np.ones(N,dtype=bool);transmitted=np.zeros(N,dtype=bool)
for _ in range(32):
    exits=inside&(rng.random(N)>=R);transmitted|=exits&towards_out
    inside &= ~exits;towards_out=np.where(inside,~towards_out,towards_out)
assert inside.sum()==0
observed=transmitted.mean();delta_only=observed
# Idealized radiance components: direct emitter C, delta-only connection S,
# diffuse-accessible D, and glass-between-camera-and-diffuse M.
C=.20;S=.80*observed;D=.30;M=.40*observed
truth=C+S+D+M;particle=C+D;corrected=particle+S;sum_full=particle+truth
print('n R analytic_T sampled_T sample_count remaining')
print(n,format(R,'.9f'),format(T,'.9f'),format(observed,'.9f'),N,inside.sum())
print('C S D M full particle delta_corrected particle_plus_full')
print(*(format(x,'.9f') for x in (C,S,D,M,truth,particle,corrected,sum_full)))
assert abs(observed-T)<.002
assert abs((truth-corrected)-M)<1e-12
assert abs((sum_full-truth)-particle)<1e-12
