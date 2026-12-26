from pathlib import Path
import sys,csv,io,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent));import measured_brdf
root=Path(__file__).resolve().parent.parent;p=root/'experiments/simulation/64-measured-spectral-brdf/render_light_blue.csv'
with p.open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
ti=np.array([float(r['theta_in']) for r in rows]);to=np.array([float(r['theta_out']) for r in rows]);pi=np.array([float(r['phi_in']) for r in rows]);po=np.array([float(r['phi_out']) for r in rows]);az=np.abs((po-pi+180)%360-180)
train=(ti<=54.1)&(to<=52.6);test=~train
m=measured_brdf.MeasuredBRDF(p,train_mask=train);print('isfh_train',train.sum(),'withheld',test.sum())
a=np.radians(np.minimum(ti[test],54));b=np.radians(np.minimum(to[test],52.5));c=np.radians(az[test]);wi=np.stack([np.sin(a),np.zeros_like(a),np.cos(a)],axis=1);wo=np.stack([np.sin(b)*np.cos(c),np.sin(b)*np.sin(c),np.cos(b)],axis=1)
for wavelength in (400,450,500,550,600,650,700,750):
 pred=m.evaluate(wo,wi,np.full(test.sum(),wavelength));truth=np.array([float(r[f'w{wavelength}']) for r,t in zip(rows,test) if t]);err=np.abs(pred-truth);print(f'isfh_wave={wavelength} mean_abs={err.mean():.9f} median_abs={np.median(err):.9f} p95_abs={np.quantile(err,.95):.9f} max_abs={err.max():.9f}');assert np.isfinite(err).all()
source=root/'renderer/local-data/starr-grey.dat'
if not source.exists(): print('STARR check skipped: run renderer/fetch_starr.py');sys.exit(0)
raw=source.read_text(encoding='ascii');data={};prev=[[None,None] for _ in range(4)]
for row in list(csv.reader(io.StringIO(raw.replace('\r','\n'))))[1:]:
 for k in range(4):
  block=row[5*k:5*k+4]
  if len(block)<4:continue
  if block[0].strip():prev[k][0]=float(block[0])
  if block[1].strip():prev[k][1]=float(block[1])
  if block[2].strip() and block[3].strip() and None not in prev[k]:data[(prev[k][0],prev[k][1],float(block[2]))]=float(block[3])
print('starr_records',len(data))
training=[]
for (inc,obs,wav),val in data.items():
 if wav==550 and abs(obs)<=60:training.append((inc,abs(obs),180. if obs<0 else 0.,max(val,0)))
training=np.array(training);errors=[]
for inc in (15.,30.,45.,60.):
 for obs in (-75.,75.):
  target_az=180. if obs<0 else 0.;weight=np.sin(np.radians(min(inc,67.5)));dist=(training[:,0]-inc)**2+(training[:,1]-67.5)**2+(weight*(training[:,2]-target_az))**2
  ids=np.argpartition(dist,11)[:12];w=1/np.sqrt(np.maximum(dist[ids],1e-20));pred=float(np.sum(w*training[ids,3])/np.sum(w));truth=data[(inc,obs,550.)];err=abs(pred-truth);errors.append(err);print(f'starr_inc={inc:.0f} obs={obs:.0f} measured={truth:.6f} predicted={pred:.6f} abs_error={err:.6f}')
print(f'starr_550_mean_abs={np.mean(errors):.9f} median_abs={np.median(errors):.9f} max_abs={max(errors):.9f}');assert len(data)==1804 and len(errors)==8 and max(errors)>1;print('assert: passed')
