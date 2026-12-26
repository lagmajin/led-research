from pathlib import Path
import csv,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent));import measured_brdf
p=Path(__file__).resolve().parent.parent/'experiments/simulation/64-measured-spectral-brdf/render_light_blue.csv'
with p.open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
ti=np.array([float(r['theta_in']) for r in rows]);to=np.array([float(r['theta_out']) for r in rows]);pi=np.array([float(r['phi_in']) for r in rows]);po=np.array([float(r['phi_out']) for r in rows]);az=np.abs((po-pi+180)%360-180)
groups=np.stack([np.rint(ti/9).astype(int),np.rint(to/7.5).astype(int),np.rint(az/22.5).astype(int)],axis=1);groups[np.minimum(ti,to)<.5,2]=0
_,inverse=np.unique(groups,axis=0,return_inverse=True);rng=np.random.default_rng(650);chosen=rng.choice(np.arange(inverse.max()+1),size=int((inverse.max()+1)*.2),replace=False);test=np.isin(inverse,chosen);print('groups',inverse.max()+1,'test',test.sum(),'train',(~test).sum())
a=np.radians(ti[test]);b=np.radians(to[test]);c=np.radians(az[test]);wi=np.stack([np.sin(a),np.zeros_like(a),np.cos(a)],axis=1);wo=np.stack([np.sin(b)*np.cos(c),np.sin(b)*np.sin(c),np.cos(b)],axis=1)
scores={}
for m in ['nearest','idw']:
 mat=measured_brdf.MeasuredBRDF(p,method=m,train_mask=~test)
 for wave in (400,450,500,550,600,650,700,750):
  pred=mat.evaluate(wo,wi,np.full(len(a),wave));truth=np.array([float(r[f'w{wave}']) for r,keep in zip(rows,test) if keep]);err=np.abs(pred-truth);scores[(m,wave)]=float(err.mean());print(f'{m} {wave} mean={err.mean():.9f} rmse={np.sqrt(np.mean(err**2)):.9f} p95={np.quantile(err,.95):.9f} max={err.max():.9f}')

for wave in (400,450,500,550,600,650,700,750): assert scores[('idw',wave)] < scores[('nearest',wave)]
# Evaluate across a lookup-cell boundary; trilinear weights should meet continuously.
angles=np.radians(np.array([30-1e-6,30+1e-6]));wi=np.stack([np.sin(angles),np.zeros(2),np.cos(angles)],axis=1)
wo=np.tile([np.sin(np.radians(45)),0,np.cos(np.radians(45))],(2,1));near=mat.evaluate(wo,wi,np.full(2,550.))
assert np.all(near>=0) and abs(near[0]-near[1])<1e-6
print(f'cell_boundary_delta={abs(near[0]-near[1]):.12f}')
print('assert: passed')
