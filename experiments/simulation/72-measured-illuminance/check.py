"""Independent direct-light check and measured-band comparison (NumPy only)."""
from pathlib import Path
import csv,numpy as np
p=Path(__file__).resolve().parent
with (p/'illuminance_results.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
a=np.array([[float(r[k]) for k in ('reported_band_low_lx','reported_band_high_lx','direct_lx','indirect_lx','predicted_lx','stderr_lx','seed2_predicted_lx','seed2_stderr_lx')] for r in rows]);assert a.shape==(5,8) and np.isfinite(a).all()
w,h=6.78,6.72;points=np.array([[w/14,h/14,.8],[13*w/14,h/14,.8],[w/14,13*h/14,.8],[13*w/14,13*h/14,.8],[w/2,h/2,.8]])
lamps=np.array([[w*.25,h*.25,3.14],[w*.75,h*.25,3.14],[w*.25,h*.75,3.14],[w*.75,h*.75,3.14]])
v=lamps[None,:,:]-points[:,None,:];r=np.linalg.norm(v,axis=2);I=np.array([2182.,2196.,2203.,2182.])/(4*np.pi);direct=np.sum(I[None,:]*v[:,:,2]/r**3,axis=1)
assert np.allclose(direct,a[:,2],atol=1e-8) and np.allclose(a[:,2]+a[:,3],a[:,4],atol=2e-9)
ref=(a[:,0]+a[:,1])/2;delta=a[:,4]-ref
print('point band_low_lx band_high_lx midpoint_lx model_lx mc_stderr_lx error_percent seed2_model_lx')
for row,ref0,d,r0 in zip(a,ref,delta,rows):print(f"{r0['point']} {row[0]:.0f} {row[1]:.0f} {ref0:.3f} {row[4]:.6f} {row[5]:.6f} {100*d/ref0:.6f} {row[6]:.6f}")
print(f'five_point midpoint_mean {ref.mean():.6f} model_mean {a[:,4].mean():.6f} rmse {np.sqrt(np.mean(delta**2)):.6f} mean_bias_percent {100*delta.mean()/ref.mean():.6f} within_band {np.sum((a[:,4]>=a[:,0])&(a[:,4]<=a[:,1]))}/5')
print('source distribution unknown; isotropic point approximation, inferred sensor placement, no photo validation')
base=p.parents[2]/'renderer';old=[base/f'output-office-v4-seed{i}/room_linear.npy' for i in range(220,228)];fixed=[base/f'output-office-fixed-seed{i}/room_linear.npy' for i in range(220,228)]
if all(f.exists() for f in old+fixed):
 k=np.array([.2126,.7152,.0722]);x=np.mean([np.load(f).astype(np.float64)@k for f in old],axis=0);y=np.mean([np.load(f).astype(np.float64)@k for f in fixed],axis=0);mask=(x+y)/2>1e-4;d=y-x
 print(f'paired_fhd_8x2048 pixels {mask.sum()} mean_standard {x[mask].mean():.12f} mean_fixed {y[mask].mean():.12f} mean_difference {d[mask].mean():.12f} rms_difference {np.sqrt(np.mean(d[mask]**2)):.12f} rms_over_mean_percent {100*np.sqrt(np.mean(d[mask]**2))/((x[mask]+y[mask]).mean()/2):.9f}')
if all(f.exists() for f in fixed):
 lum=[np.load(f).astype(np.float64)@k for f in fixed];a=np.mean(lum[:4],axis=0);b=np.mean(lum[4:],axis=0);m=(a+b)/2>1e-4;diff=a-b
 print(f'fixed_independent_groups_spp 8192 pixels {m.sum()} rmse {np.sqrt(np.mean(diff[m]**2)):.9f} rmse_over_mean_percent {100*np.sqrt(np.mean(diff[m]**2))/((a[m]+b[m]).mean()/2):.6f}')
