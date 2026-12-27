"""Equal-exposure, no-clipping comparison of 16k and 32k independent samples."""
from pathlib import Path
import json
import numpy as np
import office_realistic
import mitsuba as mi
from eye import encode,write_png

mi.set_variant('cuda_ad_spectral');root=Path('renderer');out=root/'output120-final';out.mkdir(exist_ok=True)
dirs=[('output119-first',11921),('output119-extra',11929),('output120-first',12021),('output120-extra',12029)]
groups=[];timings=[]
for name,seed in dirs:
 d=root/name;meta=json.loads((d/'halogen114.json').read_text());profile=json.loads((d/'profile.json').read_text())
 assert meta['capsule'] and meta['leads'] and meta['rr_depth']==3 and abs(meta['source_lm']-234.92463621319428)<1e-9
 assert profile['width']==1920 and profile['height']==1080 and profile['spp']==1024
 frames=[np.load(d/f'pass-{seed+i}.npy') for i in range(8)]
 assert all(x.shape==(1080,1920,3) for x in frames)
 groups.append(np.mean(np.stack(frames),axis=0,dtype=np.float64).astype('float32'));timings+=profile['render_seconds']
old=(groups[0]+groups[1])/2;new=(old+(groups[2]+groups[3])/2)/2
np.save(out/'linear-16384.npy',old);np.save(out/'linear-32768.npy',new)
den=mi.OptixDenoiser(input_size=mi.ScalarVector2u(1920,1080))
for name,arr in [('16384',old),('32768',new)]:
 write_png(out/f'{name}-raw.png',encode(np.maximum(arr,0),20.))
 image=np.asarray(den(mi.Bitmap(np.maximum(arr,0)*20.))).astype('float32')/20.
 write_png(out/f'{name}-denoised.png',encode(np.maximum(image,0),20.))
y=np.einsum('ijk,k->ij',new,np.array([.2126,.7152,.0722]));mask=(y>1e-5)&(y<.02)
noise16=np.sqrt(np.mean(((((groups[0]-groups[1])**2)+((groups[2]-groups[3])**2))/8)[mask]))
noise32=np.sqrt(np.mean((((((groups[0]+groups[1])-(groups[2]+groups[3]))/2)**2)/4)[mask]))
data={'mask_pixels':int(mask.sum()),'noise_16384_linear_rgb_rms_proxy':float(noise16),'noise_32768_linear_rgb_rms_proxy':float(noise32),'ratio':float(noise32/noise16),'render_seconds':timings,'added_render_seconds':float(sum(timings[16:])),'scope':'Split-sample noise in linear RGB, not physical correctness or denoiser accuracy.'}
(out/'noise.json').write_text(json.dumps(data,indent=2),encoding='utf8');print(json.dumps(data))
