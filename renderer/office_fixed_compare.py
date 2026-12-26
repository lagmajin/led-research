"""Compare matching independent seeds for standard vs fixed measured plugin."""
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent;old=[];fixed=[]
for seed in range(220,228):
 x=np.load(base/f'output-office-v4-seed{seed}/room_linear.npy').astype(np.float64)
 y=np.load(base/f'output-office-fixed-seed{seed}/room_linear.npy').astype(np.float64)
 assert x.shape==y.shape==(1080,1920,3) and np.isfinite(x).all() and np.isfinite(y).all();old.append(x);fixed.append(y)
a=np.mean(old,axis=0);b=np.mean(fixed,axis=0);k=np.array([.2126,.7152,.0722]);x=a@k;y=b@k;m=(x+y)/2>1e-4;delta=y-x
print('paired_8_seeds spp_each_image 2048 effective_spp 16384')
print(f'pixels {m.sum()} mean_standard {x[m].mean():.12f} mean_fixed {y[m].mean():.12f} mean_difference {delta[m].mean():.12f} rms_difference {np.sqrt(np.mean(delta[m]**2)):.12f} rms_over_mean_percent {100*np.sqrt(np.mean(delta[m]**2))/((x[m]+y[m]).mean()/2):.9f}')
print('absolute_difference_p50_p95_p99',np.percentile(abs(delta[m]),[50,95,99]));print('same-seed image comparison includes Monte Carlo effects; not independent physical accuracy validation')
