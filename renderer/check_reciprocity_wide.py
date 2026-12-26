from pathlib import Path
import csv,sys,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent));import measured_brdf
root=Path(__file__).resolve().parent.parent;p=root/'experiments/simulation/64-measured-spectral-brdf/render_light_blue.csv'
with p.open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
ti=np.array([float(r['theta_in']) for r in rows]);to=np.array([float(r['theta_out']) for r in rows]);pi=np.array([float(r['phi_in']) for r in rows]);po=np.array([float(r['phi_out']) for r in rows]);az=np.abs((po-pi+180)%360-180)
train=ti<=67.5;test=~train;m=measured_brdf.MeasuredBRDF(p,train_mask=train);print('train',train.sum(),'reciprocal_holdout',test.sum())
a=np.radians(to[test]);b=np.radians(ti[test]);c=np.radians(az[test]);wi=np.stack([np.sin(a),np.zeros_like(a),np.cos(a)],axis=1);wo=np.stack([np.sin(b)*np.cos(c),np.sin(b)*np.sin(c),np.cos(b)],axis=1)
for wave in (400,450,500,550,600,650,700,750):
 pred=m.evaluate(wo,wi,np.full(test.sum(),wave));truth=np.array([float(r[f'w{wave}']) for r,t in zip(rows,test) if t]);e=np.abs(pred-truth);print(f'wave={wave} mean_abs={e.mean():.9f} median_abs={np.median(e):.9f} p95_abs={np.quantile(e,.95):.9f} max_abs={e.max():.9f}');assert np.isfinite(e).all()
aidx=np.flatnonzero((np.abs(ti)<.11)&(np.abs(to-45)<.11)&(np.abs((po-180+180)%360-180)<.2));bidx=np.flatnonzero((np.abs(ti-45)<.11)&(np.abs(to)<.11))
print('pair_indices',aidx.tolist(),bidx.tolist());assert len(aidx)==len(bidx)==1
va=float(rows[aidx[0]]['w550']);vb=float(rows[bidx[0]]['w550']);print(f'measured_pair_A={va:.9f} measured_pair_B={vb:.9f} absolute_gap={abs(va-vb):.9f} ratio={va/vb:.9f}');assert abs(va-vb)>.05
print('assert: passed')
