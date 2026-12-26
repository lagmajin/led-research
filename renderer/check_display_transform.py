"""Validate the gamut bound, monotonic neutral response and RGB ratio."""
import numpy as np
from display_transform import transform, srgb_encode
rng=np.random.default_rng(69069)
x=np.exp(rng.uniform(-8,8,size=(100000,3)))
y=transform(x)
assert np.isfinite(y).all() and y.min() >= 0 and y.max() <= 1
assert np.allclose(y/y[:,0,None],x/x[:,0,None],rtol=1e-12,atol=1e-12)
g=np.array([0.,.18,.5,1.,2.,8.,100.]); neutral=np.repeat(g[:,None],3,axis=1)
a=transform(neutral); c=transform(neutral,mode='clip')
assert np.all(np.diff(a[:,0])>0) and np.allclose(a[:,0],g/(1+g))
assert np.allclose(srgb_encode(np.array([0.,1.])),[0.,1.])
print('scene_linear clip shoulder srgb_shoulder')
for v,cv,av,sv in zip(g,c[:,0],a[:,0],srgb_encode(a)[:,0]): print(f'{v:.2f} {cv:.9f} {av:.9f} {sv:.9f}')
print('random_samples 100000 seed 69069 gamut and RGB ratio: passed')
