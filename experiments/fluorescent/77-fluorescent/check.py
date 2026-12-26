"""Average measured fluorescent spectra rather than substituting mean temperature."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[3]
a=np.loadtxt(root/'experiments/fluorescent/52-measured-temperature-spd/osram_18w_840_temperature.csv',delimiter=',',skiprows=1);c=np.loadtxt(root/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
w=a[:,0];sel=(w>=360)&(w<=830);w=w[sel];s=a[sel,1:];cmf=np.stack([np.interp(w,c[:,0],c[:,j]) for j in (1,2,3)],axis=1);temps=np.array([5,10,15,20,22,25,30,35]);xyz=np.trapezoid(s[:,:,None]*cmf[:,None,:],w,axis=0)
def uv(v):
 d=v[0]+15*v[1]+3*v[2];return np.array([4*v[0]/d,9*v[1]/d])
def xy(v):return v[:2]/v.sum()
ref=xyz[3];print('pair_C mean_C mean_illuminance_lx fixed20_lx fixed_relative_error_pct mix_x mix_y duv_to_fixed chromaticity_mean_diff')
for t1,t2 in ((5,35),(10,30),(15,25)):
 i=int(np.flatnonzero(temps==t1)[0]);j=int(np.flatnonzero(temps==t2)[0]);z=(xyz[i]+xyz[j])/2;mix=(s[:,i]+s[:,j])/2;z2=np.trapezoid(mix[:,None]*cmf,w,axis=0);assert np.allclose(z,z2,rtol=1e-13,atol=1e-12)
 col=xy(z);delta=np.linalg.norm(uv(z)-uv(ref));xy_unweighted=(xy(xyz[i])+xy(xyz[j]))/2
 print(f'{t1}/{t2} {(t1+t2)/2:.0f} {683*z[1]:.9f} {683*ref[1]:.9f} {100*(ref[1]/z[1]-1):+.9f} {col[0]:.9f} {col[1]:.9f} {delta:.9f} {np.linalg.norm(xy_unweighted-col):.9f}')
 if (t1,t2)==(5,35):assert abs(ref[1]/z[1]-1)>.2 and np.linalg.norm(xy_unweighted-col)>1e-4
print('assert passed: equal-area linear spectra; 20 C is mean air temperature, not direct nonuniform measurement')
