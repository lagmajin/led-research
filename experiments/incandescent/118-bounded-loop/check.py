"""Fixed-seed check of masked 32-step and bounded early-exit loops."""
import numpy as np

rng=np.random.default_rng(118);n=100000;limit=32
lifetime=rng.integers(0,41,size=n);increments=rng.integers(0,100,size=(limit,n),dtype=np.int64)
def unrolled():
 depth=np.zeros(n,dtype=np.int64);value=np.zeros(n,dtype=np.int64)
 for step in range(limit):
  active=step<lifetime;depth+=active;value+=np.where(active,increments[step],0)
 return depth,value
def bounded():
 depth=np.zeros(n,dtype=np.int64);value=np.zeros(n,dtype=np.int64);step=0
 while step<limit and np.any(step<lifetime):
  active=step<lifetime;depth+=active;value+=np.where(active,increments[step],0);step+=1
 return depth,value
a=unrolled();b=bounded();print('rays',n,'max_steps',limit,'active_at_limit',np.count_nonzero(lifetime>limit));print('depth_bit_equal',np.array_equal(a[0],b[0]),'sum_bit_equal',np.array_equal(a[1],b[1]),'max_abs_sum_difference',np.max(np.abs(a[1]-b[1])))
assert all(np.array_equal(x,y) for x,y in zip(a,b));assert np.count_nonzero(lifetime>limit)>0
# A roulette survivor is weighted by 1/p; its mean is unchanged, not its variance.
p=.3;contribution=2.;N=1000000;sample=np.where(rng.random(N)<p,contribution/p,0.)
print('roulette_p',p,'exact_expectation',p*(contribution/p),'sample_mean',sample.mean(),'sample_variance',sample.var())
assert abs(sample.mean()-contribution)<.02
