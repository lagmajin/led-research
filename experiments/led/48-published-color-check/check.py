import numpy as np

# Keppens thesis Table 6.3, W42D-1 at junction temperature 340 K.
# Model result and measured values are reported values, not this program's fit.
measured=np.array([90.1,.3006,.3230])
author=np.array([89.5,.3004,.3279])
# Experiment 40, unchanged illustrative parameters and Tj = Tp = 340 K.
w=np.arange(360.,831.)
trap=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
def g(mu,lo,hi=None):
    sigma=lo if hi is None else np.where(w<mu,lo,hi)
    return np.exp(-.5*((w-mu)/sigma)**2)
cmf=np.array([1.056*g(599.8,37.9,31)+.362*g(442,16,26.7)-.065*g(501.1,20.4,26.2),
              .821*g(568.8,46.9,40.5)+.286*g(530.9,16.3,31.1),
              1.217*g(437,11.8,36)+.681*g(459,26,13.8)])
def uv(x,y):
    den=-2*x+12*y+3
    return np.array([4*x/den,9*y/den])
def chroma(s):
    xyz=np.array([trap(s*row,w) for row in cmf]); return xyz[:2]/xyz.sum()
tj=340-273.15; delta=tj-25; peak=450+.05*delta
blue=g(peak,11); blue/=trap(blue,w)
ph=g(555,50,70); ph/=trap(ph,w)
c=np.exp(-.00075*delta); q=np.exp(np.log(.94)*delta/60)
s=c*(.10*blue+.65*q*(peak/450)*ph)
model_xy=chroma(s)
print('W42D-1, Tj=340 K; source Table 6.3 (Tp not reported)')
print('model flux_lm x y delta_uprimevprime relative_flux_error_pct')
for name,flux,x,y in [('measurement',*measured),('author_model',*author)]:
    diff=np.linalg.norm(uv(x,y)-uv(*measured[1:]))
    print(f'{name:12s} {flux:.3f} {x:.6f} {y:.6f} {diff:.6f} {100*(flux/measured[0]-1):+.6f}')
print('experiment40_unfitted no_absolute_flux',f'{model_xy[0]:.6f}',f'{model_xy[1]:.6f}',f'{np.linalg.norm(uv(*model_xy)-uv(*measured[1:])):.6f}')
assert np.allclose(chroma(7*s),model_xy,atol=1e-14)
assert abs((author[0]/measured[0]-1)*100+.6659267)<1e-5
assert np.linalg.norm(uv(*model_xy)-uv(*measured[1:]))>np.linalg.norm(uv(*author[1:])-uv(*measured[1:]))
print('assert: passed')
