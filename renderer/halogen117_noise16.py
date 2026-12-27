"""Compare paired independent 4096 and 8192 spp estimates on the same model."""
from pathlib import Path
import json
import numpy as np
from eye import encode,write_png

p=Path('renderer/output117-final')
rgb=np.stack([np.load(p/f'pass-{s}.npy') for s in range(11721,11737)])
y=rgb@np.array([.212671,.715160,.072169],dtype=np.float32)
avg=y.mean(0);mask=(avg>1e-5)&(avg<.02)
q=np.stack([y[i:i+4].mean(0) for i in range(0,16,4)])
noise4=np.sqrt(np.mean(((q[0]-q[1])**2+(q[2]-q[3])**2)[mask])/4)
noise8=np.sqrt(np.mean((q[:2].mean(0)-q[2:].mean(0))[mask]**2)/2)
result={'mask_pixels':int(mask.sum()),'mask_y_min':1e-5,'mask_y_max':.02,'mask':'based on 16-seed average and hence data-dependent','mean_y':float(avg[mask].mean()),'four_pass_noise_proxy':float(noise4),'eight_pass_noise_proxy':float(noise8),'proxy_ratio':float(noise8/noise4),'note':'independent split differences; no independent 16-pass reference; OptiX excluded'}
print(json.dumps(result,indent=2));(p/'noise.json').write_text(json.dumps(result,indent=2),encoding='utf8')
write_png(p/'raw-8192.png',encode(np.maximum(rgb[:8].mean(0),0),20.))
