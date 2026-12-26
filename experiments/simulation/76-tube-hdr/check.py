"""NumPy verification of axial profile normalization and SDR luminance mapping."""
from pathlib import Path
import sys
import numpy as np
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root/'renderer'));from tube_hdr import display,YCOEFF
R=.016;L=1.2;end=.04;active=L-2*end
exact=1-.9*.12*(1-np.exp(-.5/.12));print('exact_continuous_unscaled_mean',f'{exact:.12f}')
print('segments raw_mean relative_mean_error_percent normalized_side_mean total_side_ratio')
for n in (4,8,16,64,1024):
 u=(np.arange(n)+.5)/n;v=1-.45*np.exp(-np.minimum(u,1-u)/.12)+.12*np.cos(4*np.pi*u);norm=v*L/(active*np.mean(v));ratio=active/L*norm.mean();print(n,f'{v.mean():.12f}',f'{100*(v.mean()/exact-1):+.9f}',f'{norm.mean():.12f}',f'{ratio:.12f}');assert np.all(norm>0) and abs(ratio-1)<1e-12
 if n==8: print('profile_8_normalized',*[f'{z:.9f}' for z in norm])
inputs=np.array([[2.,-.4,.2],[.1,.2,.4],[5.,4.,3.],[0.,0.,0.]]); exposure=20.; output=display(inputs,exposure);srcY=inputs@YCOEFF;target=exposure*srcY/(1+exposure*srcY);err=np.max(np.abs(output@YCOEFF-target));print('display_luminance_max_abs_error',f'{err:.12e}','display_min',f'{output.min():.9f}','display_max',f'{output.max():.9f}');assert err<1e-12 and np.all((output>=0)&(output<=1));print('shoulder_example_exposed_Y raw_clip shoulder')
for v in (0.1,1.,10.):
 print(f'{v:.3f}',f'{min(v,1):.9f}',f'{v/(1+v):.9f}')
assert 10/11>1/2>.1/1.1
n=1.52;r=((n-1)/(n+1))**2;rt=2*r/(1+r);print('glass_normal_interface_R',f'{r:.12f}','thin_slab_incoherent_R',f'{rt:.12f}');assert 0<r<rt<1
print('assert: passed')
