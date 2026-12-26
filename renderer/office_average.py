"""Average four equal-spp independent linear output passes, no tone mapping."""
from pathlib import Path
import numpy as np
from eye import write_png,encode
p=Path(__file__).resolve().parent
files=[p/'output-task70-office/room_linear.npy']+[p/f'output-task70-office-seed{x}/room_linear.npy' for x in (43,44,45)]
imgs=[np.load(f).astype(np.float64) for f in files]
assert all(a.shape==(1080,1920,3) and np.isfinite(a).all() for a in imgs)
a=(imgs[0]+imgs[1])/2;b=(imgs[2]+imgs[3])/2
avg=(a+b)/2
out=p/'output-task70-office-8192';out.mkdir(exist_ok=True)
np.save(out/'room_linear.npy',avg.astype(np.float32));write_png(out/'office_preview.png',encode(np.maximum(avg,0),20.))
k=np.array([.2126,.7152,.0722]);l1=a@k;l2=b@k;lm=(l1+l2)/2;diff=l1-l2;mask=lm>1e-4
print('two independent groups: each 4096 spp, combined 8192 spp')
print('rmse',np.sqrt(np.mean(diff[mask]**2)),'rmse_over_mean',np.sqrt(np.mean(diff[mask]**2))/np.mean(lm[mask]))
print('difference percentiles 50 95 99',np.percentile(abs(diff[mask]),[50,95,99]));print('saved',out)
