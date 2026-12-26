from pathlib import Path
import json
import numpy as np
r=Path(__file__).resolve().parent; weights=np.array([.2126729,.7151522,.072175]); weights/=weights.sum(); out={}
for name in ('independent','multijitter'):
 p=r/f'output-fhd79-{name}'; ys=np.stack([np.load(p/f'pass-{i}.npy')@weights for i in range(920,928)]); mean=ys.mean(axis=0); mask=mean>1e-8; roi=np.zeros(mask.shape,bool);roi[700:1050,1300:1850]=True;roi &=mask
 v=ys.var(axis=0,ddof=1);gm=ys.mean(axis=(1,2));rm=ys[:,roi].mean(axis=1);profile=json.loads((p/'profile.json').read_text()); times=np.array(profile['render_seconds']); out[name]=dict(mean=float(mean.mean()),roi_mean=float(mean[roi].mean()),mean_sem=float(gm.std(ddof=1)/np.sqrt(8)),roi_mean_sem=float(rm.std(ddof=1)/np.sqrt(8)),rms=float(np.sqrt(v[mask].mean()/8)/mean[mask].mean()),roi_rms=float(np.sqrt(v[roi].mean()/8)/mean[roi].mean()),seconds=float(times.sum()),warm=float(times[1:].mean()))
 print(name,json.dumps(out[name],sort_keys=True))
a,b=out['independent'],out['multijitter']
for k in ('rms','roi_rms'):
 print(k,'noise_ratio',b[k]/a[k],'variance_time_ratio',(b[k]/a[k])**2*b['seconds']/a['seconds'])
for k in ('mean','roi_mean'):
 print(k,'difference',b[k]-a[k],'combined_sem',np.hypot(a[k+'_sem'],b[k+'_sem']))
(r/'output-fhd79-summary.json').write_text(json.dumps(out,indent=2),encoding='utf8')
