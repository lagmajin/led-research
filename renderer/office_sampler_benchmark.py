"""Compare randomized sampler replicates and wall-clock costs at fixed SPP."""
from pathlib import Path
import json
import numpy as np
root=Path(__file__).resolve().parent;Y=np.array([.2126729,.7151522,.072175]);Y/=Y.sum();results={}
for name in ('independent','ldsampler','multijitter'):
 p=root/f'output-sampler79-{name}';arr=np.stack([np.load(p/f'pass-{i}.npy') for i in range(910,918)]).astype(np.float64);y=arr@Y;mean=y.mean(axis=0);mask=mean>1e-8;roi=np.zeros(mask.shape,bool);roi[233:350,433:616]=True;roi &=mask;var=y.var(axis=0,ddof=1);profile=json.loads((p/'profile.json').read_text());times=np.array(profile['render_seconds']);
 all_rms=np.sqrt(np.mean(var[mask])/len(y))/np.mean(mean[mask]);roi_rms=np.sqrt(np.mean(var[roi])/len(y))/np.mean(mean[roi]);global_means=y.mean(axis=(1,2));roi_means=y[:,roi].mean(axis=1)
 print(name,'spp',len(y)*256,'meanY',f'{mean.mean():.12f}','roi_meanY',f'{mean[roi].mean():.12f}','seed_sem_meanY',f'{global_means.std(ddof=1)/np.sqrt(len(y)):.12f}','roi_sem_meanY',f'{roi_means.std(ddof=1)/np.sqrt(len(y)):.12f}','rms_sem_relative',f'{all_rms:.9f}','roi_rms_sem_relative',f'{roi_rms:.9f}','render_total_seconds',f'{times.sum():.6f}','warm_mean_seconds',f'{times[1:].mean():.6f}','preprocess_seconds',f"{profile['preprocess_seconds']:.6f}")
 results[name]=(mean,global_means,roi_means)
for name in ('ldsampler','multijitter'):
 a=results['independent'];b=results[name];d=b[1].mean()-a[1].mean();se=np.sqrt(a[1].var(ddof=1)/len(a[1])+b[1].var(ddof=1)/len(b[1]));print('mean_difference',name,'vs_independent',f'{d:+.12f}','combined_seed_sem',f'{se:.12f}','z',f'{d/se:+.6f}')
