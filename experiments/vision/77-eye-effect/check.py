"""Positive optical-scatter kernel and concave display-curve ordering."""
import numpy as np
N=129; B=.02; center=N//2
K=np.array([.1,.2,.4,.2,.1],float)
def scatter(x):return sum(weight*np.roll(x,shift) for weight,shift in zip(K,(-2,-1,0,1,2)))
def tone(x):return x/(1+x)
print('source_peak K_then_T_center T_then_K_center K_then_T_neighbor T_then_K_neighbor max_difference mean_difference')
for peak in (1.,10.,100.):
 x=np.full(N,B);x[center]=peak
 linear=scatter(x); scene=tone(linear); display=scatter(tone(x));delta=scene-display
 print(f'{peak:.1f} {scene[center]:.9f} {display[center]:.9f} {scene[center+1]:.9f} {display[center+1]:.9f} {delta.max():.9f} {delta.mean():.9f}')
 assert np.min(delta)>-1e-14 and abs(np.sum(linear)-np.sum(x))<1e-10
 # Direct five-tap convex average is independently checked at the center.
 direct=sum(K[j]*x[(center-(j-2))%N] for j in range(5));assert abs(direct-linear[center])<1e-12
x=np.full(N,B);x[center]=10
errs=[]
for e in (.25,.5,1.,2.):errs.append(np.max(np.abs(scatter(e*x)-e*scatter(x))))
print('exposure_commute_max_absolute_error',f'{max(errs):.12e}')
# Independent random test over 10000 nonnegative five-sample neighborhoods.
rng=np.random.default_rng(777777);a=rng.lognormal(0.,2.,size=(10000,5));gap=tone(a@K)-tone(a)@K
print('random_seed',777777,'neighborhoods',len(a),'minimum_gap',f'{gap.min():.12e}','maximum_gap',f'{gap.max():.9f}')
assert gap.min()>-1e-14 and max(errs)<1e-12
print('assert: passed')
