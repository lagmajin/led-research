"""NumPy checks: measured relative intensity and hemispherical flux."""
from pathlib import Path
import importlib.util
import numpy as np
p=Path(__file__).resolve().parent
v=np.loadtxt(p/'ldt_profile.csv',delimiter=',',skiprows=1)
assert v.shape==(181,3) and np.all(v[:,1:]>=0) and np.allclose(np.diff(v[:,0]),.5)
assert v[0,1]>0 and v[0,1]==v[0,2]
print('gamma_deg I_C0_over_nadir I_C90_over_nadir lambert')
for deg in [0,30,45,60,75]:
 row=v[2*deg]; print(f'{deg:3d} {row[1]/v[0,1]:.9f} {row[2]/v[0,1]:.9f} {np.cos(np.deg2rad(deg)):.9f}')
th=np.linspace(0,np.pi/2,10001); avg=(np.interp(th*180/np.pi,v[:,0],v[:,1])+np.interp(th*180/np.pi,v[:,0],v[:,2]))/(2*v[0,1]); ratio=2*np.trapezoid(avg*np.sin(th),th)
print(f'downward_flux_ratio_equal_nadir {ratio:.9f}')
assert abs(ratio-0.5658773635)<1e-8
assert np.all(v[150:,1:]==0)
# Load actual renderer lookup and compare to independent tabular bilinear formula.
path=p.parents[2]/'renderer/office_light.py'
spec=importlib.util.spec_from_file_location('office_light',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
rng=np.random.default_rng(7070);th=rng.uniform(0,90,10000);ph=rng.uniform(0,360,10000);f=np.minimum(np.mod(ph,180),180-np.mod(ph,180))/90
reference=((1-f)*np.interp(th,v[:,0],v[:,1])+f*np.interp(th,v[:,0],v[:,2]))/v[0,1]
assert np.allclose(m.intensity_np(v[:,1:].T,th,ph),reference,rtol=1e-12,atol=1e-12)
print('table interpolation 10000 angles seed 7070: passed')
base=p.parents[2]/'renderer';files=[base/f'output-office-v2-seed{i}/room_linear.npy' for i in range(100,116)]
if all(f.exists() for f in files):
 k=np.array([.2126,.7152,.0722]); lum=[np.load(f).astype(np.float64)@k for f in files]
 for n in (1,2,4,8):
  a=np.mean(lum[:n],axis=0);b=np.mean(lum[8:8+n],axis=0);avg=(a+b)/2;m=avg>1e-4;d=a-b
  print(f'group_spp {n*2048} pixels {m.sum()} rmse {np.sqrt(np.mean(d[m]**2)):.9f} rmse_over_mean_percent {100*np.sqrt(np.mean(d[m]**2))/np.mean(avg[m]):.6f}')
f1=base/'output-office-v2-gloss/room_linear.npy'; f2=base/'output-office-v2-diffuse/room_linear.npy'
if f1.exists() and f2.exists():
 k=np.array([.2126,.7152,.0722]);a=np.load(f1).astype(np.float64)@k;b=np.load(f2).astype(np.float64)@k;m=(a+b)/2>1e-4;d=a-b
 print(f'gloss_vs_diffuse_640x360_1024 mean_delta {np.mean(d[m]):.9f} rmse {np.sqrt(np.mean(d[m]**2)):.9f} rmse_over_mean_percent {100*np.sqrt(np.mean(d[m]**2))/np.mean(((a+b)/2)[m]):.6f} pixels {m.sum()}')
if all(f.exists() for f in files):
 a=np.mean(lum[:8],axis=0);b=np.mean(lum[8:],axis=0);mid=(a+b)/2;d=a-b
 roi=np.zeros_like(mid,dtype=bool);roi[600:,:]=True;roi &= mid>1e-4
 print(f'lower_roi_group_spp 16384 pixels {roi.sum()} rmse {np.sqrt(np.mean(d[roi]**2)):.9f} rmse_over_mean_percent {100*np.sqrt(np.mean(d[roi]**2))/np.mean(mid[roi]):.6f}')
