from pathlib import Path
import csv, hashlib
import numpy as np
import measured_brdf,photometry
p=Path(__file__).resolve().parent.parent/'experiments/simulation/64-measured-spectral-brdf/render_light_blue.csv'
with p.open(encoding='utf8',newline='') as f:
 rows=list(csv.DictReader(f))
ti=np.array([float(r['theta_in']) for r in rows]);to=np.array([float(r['theta_out']) for r in rows]);pi=np.array([float(r['phi_in']) for r in rows]);po=np.array([float(r['phi_out']) for r in rows]);az=np.abs((po-pi+180)%360-180)
y=np.array([float(r['w550']) for r in rows]);estimate=np.empty(len(y))
for i in range(len(y)):
 weight=np.sin(np.radians(min(ti[i],to[i])));d=(ti-ti[i])**2+(to-to[i])**2+(weight*(az-az[i]))**2;d[i]=np.inf;estimate[i]=y[np.argmin(d)]
err=np.abs(estimate-y);print(f'leave_one_out_550nm_N={len(y)} median_abs={np.median(err):.9f} p95_abs={np.quantile(err,.95):.9f} max_abs={err.max():.9f} mean_ref={y.mean():.9f}')
assert np.isfinite(err).all()
m=measured_brdf.MeasuredBRDF(p);a=np.array([[0.,0.,1.],[.3,0,np.sqrt(.91)]]);f=m.evaluate(a,a,np.array([500.,600.]));assert np.isfinite(f).all() and (f>=0).all();print('brdf_probe',f)
# Wavelength importance estimator recovers direct sum with independently drawn samples.
rng=np.random.default_rng(64); wave=np.arange(400,751,5);radiant=np.exp(-.5*((wave-530)/55)**2)+.1;refl=np.linspace(.1,.7,len(wave));pwave=radiant/radiant.sum();z=rng.choice(len(wave),size=200000,p=pwave);values=radiant.sum()*refl[z];ref=np.sum(radiant*refl);mean=values.mean();stderr=values.std(ddof=1)/np.sqrt(len(z));assert abs(mean-ref)<5*stderr
print(f'weighted_spectral_sum={ref:.9f} mc={mean:.9f} stderr={stderr:.9f}')
# Type C parser test on a synthetic full angular table with no rights restrictions.
tmp=Path(__file__).parent/'_synthetic_ies_check.tmp'
try:
 tmp.write_text('IESNA:LM-63-2002\nTILT=NONE\n1 1000 1 3 3 1 2 0 0 0\n1 1 1\n0 90 180\n0 180 360\n1 2 3 1 5 3 1 2 3\n',encoding='ascii')
 ies=photometry.IESFullTypeC(tmp);v=np.array([[0,0,1.],[-1,0,0.],[1,0,0.],[0,0,-1.]])
 actual=ies.shape(v);print('synthetic_ies_probe',actual);assert np.allclose(actual,[1/5,2/5,5/5,3/5])
finally: tmp.unlink(missing_ok=True)
real=Path(__file__).parent/'local-data/artcolor.ies'
if real.exists():
 ies=photometry.IESFullTypeC(real); scale,coarse=photometry.area_scale(ies.shape);_,dense=photometry.area_scale(ies.shape,n_mu=512,n_phi=720)
 print(f'area_integral_default={coarse:.9f} area_integral_dense={dense:.9f} relative={(coarse-dense)/dense:.9g} scale={scale:.9f}')
 assert abs(coarse-dense)/dense<1e-4
else: print('actual IES verification skipped: renderer/local-data/artcolor.ies not supplied')
print('assert: passed')
