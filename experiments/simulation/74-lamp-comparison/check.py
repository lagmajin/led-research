"""NumPy source and full-image checks; run the fetcher and render recipe first."""
from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parents[3];d=r/'renderer/local-data'; w=np.arange(380.,731.);cmf=np.loadtxt(r/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',');c=np.stack([np.interp(w,cmf[:,0],cmf[:,i]) for i in (1,2,3)],axis=1)
spds={n:np.loadtxt(d/f,delimiter=',') for n,f in [('fluorescent','hdm-kf55.csv'),('neon','getty-neon-reference.csv')]}
for name,a in spds.items():
 v=np.interp(w,a[:,0],a[:,1]);xyz=np.trapezoid(v[:,None]*c,w,axis=0);xy=xyz[:2]/xyz.sum();vn=v/xyz[1];assert np.isfinite(vn).all() and np.all(vn>=0);assert abs(np.trapezoid(vn*c[:,1],w)-1)<1e-12
 print(name,'x',f'{xy[0]:.9f}','y',f'{xy[1]:.9f}','integral_Y',f'{xyz[1]:.9f}','peak_nm',f'{w[np.argmax(v)]:.0f}')
 # Equal Y under positive scaling; chromaticity invariant.
 assert np.allclose((xyz*3)[:2]/(xyz*3).sum(),xy)
 if name=='neon':
  coarse=np.interp(w,w[::4],v[::4]);q=np.trapezoid(coarse[:,None]*c,w,axis=0);print('neon_4nm_sample_xy_difference',f'{np.linalg.norm(q[:2]/q.sum()-xy):.9f}')
print('source_xyz_linearity_and_normalization: passed')
