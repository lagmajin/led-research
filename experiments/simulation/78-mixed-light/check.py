"""Spectral superposition and nonlinear display counterexample; NumPy only."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[3];d=root/'renderer/local-data';w=np.arange(380.,731.);table=np.loadtxt(root/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',');cmf=np.stack([np.interp(w,table[:,0],table[:,i]) for i in (1,2,3)],axis=1)
a=np.loadtxt(d/'hdm-kf55.csv',delimiter=',');b=np.loadtxt(d/'CIE_std_illum_A_1nm.csv',delimiter=',');a=np.interp(w,a[:,0],a[:,1]);b=np.interp(w,b[:,0],b[:,1]);integral=lambda s:np.trapezoid(s[:,None]*cmf,w,axis=0);a/=integral(a)[1];b/=integral(b)[1]
r=np.loadtxt(d/'task70/T70_office_walls.csv',delimiter=',',skiprows=1);rho=np.interp(w,r[:,0],r[:,1]);va=integral(a*rho);vb=integral(b*rho)
print('warm_ratio reflected_Y chromaticity_x chromaticity_y max_xyz_superposition_error')
for ratio in (0.,.1,.25,.5,1.):
 xyz=integral((a+ratio*b)*rho);ref=va+ratio*vb;err=np.max(np.abs(xyz-ref));xy=xyz[:2]/xyz.sum();print(f'{ratio:.2f} {xyz[1]:.9f} {xy[0]:.9f} {xy[1]:.9f} {err:.12e}');assert err<1e-12
T=lambda x:x/(1+x); lhs=T(.4+.2);rhs=T(.4)+T(.2);print('tone_map_of_sum',f'{lhs:.9f}','sum_of_tone_maps',f'{rhs:.9f}','difference',f'{rhs-lhs:.9f}');assert abs(lhs-rhs)>.05
print('assert: passed; fluorescent measured; CIE A calculated; wall measured; fixture not matched')

# Recorded perf_counter around mi.render + host conversion; excludes setup and file I/O.
timings=np.genfromtxt(Path(__file__).with_name('front_timings.csv'),delimiter=',',names=True,dtype=None,encoding='utf-8-sig');assert len(timings)==14 and np.all(timings['seconds']>0)
for mode in ('ceiling','desk','both'):
 q=timings['seconds'][timings['mode']==mode];print('front_timing',mode,'passes',len(q),'total_seconds',f'{q.sum():.6f}','mean_seconds',f'{q.mean():.6f}','min_seconds',f'{q.min():.6f}','max_seconds',f'{q.max():.6f}')
print('front_render_only_total_seconds',f"{timings['seconds'].sum():.6f}")
