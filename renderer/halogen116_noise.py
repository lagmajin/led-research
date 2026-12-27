"""Independent-seed noise proxies for the same FHD physical model."""
from pathlib import Path
import json
import numpy as np
from eye import encode,write_png

p=Path('renderer/output116-final')
rgb=np.stack([np.load(p/f'pass-{seed}.npy') for seed in range(11601,11609)])
y=rgb@np.array([.212671,.715160,.072169],dtype=np.float32)
avg=y.mean(0);mask=(avg>1e-5)&(avg<.02)
groups=np.stack([y[i:i+2].mean(0) for i in range(0,8,2)])
noise2=np.sqrt(np.mean(((groups[0]-groups[1])**2+(groups[2]-groups[3])**2)[mask])/4)
noise4=np.sqrt(np.mean((groups[:2].mean(0)-groups[2:].mean(0))[mask]**2)/2)
scale=float(avg[mask].mean())
results={'mask_pixels':int(mask.sum()),'mask_y_min':1e-5,'mask_y_max':.02,'mean_y':scale,'two_pass_noise_proxy':float(noise2),'four_pass_noise_proxy':float(noise4),'proxy_ratio':float(noise4/noise2),'normalized_two_pass':float(noise2/scale),'normalized_four_pass':float(noise4/scale),'note':'independent split differences; no independent 8-pass reference; OptiX not assessed'}
print(json.dumps(results,indent=2));(p/'noise.json').write_text(json.dumps(results,indent=2))
write_png(p/'raw-4096.png',encode(np.maximum(rgb[:4].mean(0),0),20.))
