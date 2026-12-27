"""Compare existing office integrators at equal FHD samples, without denoising."""
from pathlib import Path
import json
import numpy as np
import office_realistic
from eye import encode,write_png

root=Path('renderer');out=root/'output121-office-compare';out.mkdir(exist_ok=True)
ref=np.load(root/'output120-final/linear-32768.npy');y=np.einsum('ijk,k->ij',ref,[.2126,.7152,.0722]);mask=(y>1e-5)&(y<.02);rows={}
for mode in ('path','ptracer'):
 d=root/f'output121-office-{mode}';profile=json.loads((d/'profile.json').read_text());meta=json.loads((d/'halogen114.json').read_text())
 assert profile['width']==1920 and profile['height']==1080 and profile['spp']==256 and meta['integrator']==mode and meta['capsule'] and meta['leads']
 x=[np.load(d/f'pass-{12171+i}.npy') for i in range(4)];mean=np.mean(np.stack(x),axis=0,dtype=np.float64).astype('float32')
 noise=np.sqrt(np.mean((((x[0]+x[1])-(x[2]+x[3]))/2)[mask]**2/4))
 np.save(out/f'{mode}.npy',mean);write_png(out/f'{mode}.png',encode(np.maximum(mean,0),20.))
 rows[mode]={'spp':1024,'render_seconds':profile['render_seconds'],'total_render_seconds':sum(profile['render_seconds']),'mean_rgb':mean.mean((0,1)).tolist(),'zero_pixels':int(np.count_nonzero(np.all(mean==0,axis=2))),'split_noise_rms_rgb':float(noise),'mask_pixels':int(mask.sum())}
result={'results':rows,'warning':'Same finite-depth office scene; path is not BDPT, particle tracing omits camera-side glass paths. Split noise cannot measure bias. No measured room truth.'}
(out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result),flush=True)
