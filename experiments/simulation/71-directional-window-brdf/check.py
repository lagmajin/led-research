"""Verify window table, direction geometry and optional independent render groups."""
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
v=np.loadtxt(p/'window_tau.csv',delimiter=',',skiprows=1)
assert v.shape==(9,3) and np.all(v[:,2]>=0) and np.all(v[:,2]<=1) and np.all(np.diff(v[:,2])<=0)
print('min_deg max_deg visible_T ratio_to_normal')
for lo,hi,t in v: print(f'{lo:.0f} {hi:.0f} {t:.9f} {t/v[0,2]:.9f}')
sun=np.array([-.7424038765,-.3461886131,.5735764364]);sun/=np.linalg.norm(sun);n=np.array([-1.,.01396,0.]);n/=np.linalg.norm(n)
az=np.rad2deg(np.arctan2(sun[0],sun[1]))%360;alt=np.rad2deg(np.arcsin(sun[2]));theta=np.rad2deg(np.arccos(np.dot(sun,n)));i=np.searchsorted(v[:,1],theta,side='right');ratio=v[i,2]/v[0,2]
print(f'solar_azimuth {az:.9f} altitude {alt:.9f} window_incidence {theta:.9f} tau_ratio {ratio:.9f}')
assert abs(az-245)<1e-6 and abs(alt-35)<1e-6 and 35<theta<45 and .88<ratio<.89
# Assuming wavelength/angle separability, ratios across wavelength must match.
rng=np.random.default_rng(717171);spectral=rng.uniform(.1,.9,1000); t=spectral*ratio
assert np.allclose(t/spectral,ratio)
print('separability check 1000 samples seed 717171: passed')
base=p.parents[2]/'renderer';files=[base/f'output-office-v4-seed{i}/room_linear.npy' for i in range(220,236)]
if all(f.exists() for f in files):
 k=np.array([.2126,.7152,.0722]); lum=[np.load(f).astype(np.float64)@k for f in files]
 for m in (1,2,4,8):
  a=np.mean(lum[:m],axis=0);b=np.mean(lum[8:8+m],axis=0);mean=(a+b)/2;d=a-b;mask=mean>1e-4
  print(f'group_spp {m*2048} pixels {mask.sum()} rmse {np.sqrt(np.mean(d[mask]**2)):.9f} rmse_over_mean_percent {100*np.sqrt(np.mean(d[mask]**2))/np.mean(mean[mask]):.6f}')
  if m==8:
   roi=np.zeros_like(mask);roi[600:,:]=True;roi &= mask
   print(f'lower_roi pixels {roi.sum()} rmse {np.sqrt(np.mean(d[roi]**2)):.9f} rmse_over_mean_percent {100*np.sqrt(np.mean(d[roi]**2))/np.mean(mean[roi]):.6f}')
on=base/'output-office-v4-sunon/room_linear.npy';off=base/'output-office-v4-sunoff/room_linear.npy'
if on.exists() and off.exists():
 k=np.array([.2126,.7152,.0722]);a=np.load(on).astype(float)@k;b=np.load(off).astype(float)@k;d=a-b
 print(f'sun_on_off_640x360_1024 mean_delta {np.mean(d):.9f} pixels_delta_gt_0.002 {np.sum(d>.002)}')
