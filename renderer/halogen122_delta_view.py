"""Experimental linear sum of camera-first-delta and particle contributions."""
from pathlib import Path
import json
import numpy as np
import office_realistic
from eye import encode,write_png

root=Path('renderer');out=root/'output122-office';out.mkdir(exist_ok=True);frames=[];times=[]
for folder,first in [('output122-delta-8192',12301),('output122-delta-extra',12309)]:
 src=root/folder;meta=json.loads((src/'camera-delta.json').read_text());profile=json.loads((src/'profile.json').read_text())
 assert meta['integrator']=='first_nonnull_delta_122' and meta['max_depth']==16 and meta['rr_depth']==3
 assert profile['width']==1920 and profile['height']==1080 and profile['spp']==1024
 frames.extend(np.load(src/f'pass-{s}.npy') for s in range(first,first+8));times+=profile['render_seconds']
assert len(frames)==16 and all(x.shape==(1080,1920,4) for x in frames)
max_cap=max(float(np.max(x[:,:,3])) for x in frames);assert max_cap==0
g=[np.mean(np.stack([x[:,:,:3] for x in frames[i:i+4]]),axis=0,dtype=np.float64).astype('float32') for i in (0,4,8,12)]
delta=(g[0]+g[1]+g[2]+g[3])/4;base=np.load(out/'leads-linear.npy');combined=base+delta
np.save(out/'experimental-correction-linear.npy',delta);np.save(out/'experimental-sum-linear.npy',combined)
write_png(out/'experimental-sum-raw.png',encode(np.maximum(combined,0),20.))
write_png(out/'experimental-sum-8192-raw.png',encode(np.maximum(base+(g[0]+g[1])/2,0),20.))
write_png(out/'experimental-correction-raw.png',encode(np.maximum(delta,0),20.))
y=np.einsum('ijk,k->ij',base,[.2126,.7152,.0722]);mask=(y>1e-5)&(y<.02)
noise8=np.sqrt(np.mean((((g[0]-g[1])**2+(g[2]-g[3])**2)/8)[mask]))
noise16=np.sqrt(np.mean((((((g[0]+g[1])-(g[2]+g[3]))/2)**2)/4)[mask]))
result={'correction_spp':16384,'base_spp':16384,'max_null_cap_alpha':max_cap,'correction_mean_rgb':delta.mean((0,1),dtype=np.float64).tolist(),'correction_nonzero_pixels':int(np.count_nonzero(np.any(delta!=0,axis=2))),'correction_8192_split_noise_rms_rgb':float(noise8),'correction_16384_split_noise_rms_rgb':float(noise16),'noise_ratio_16384_to_8192':float(noise16/noise8),'mask_pixels':int(mask.sum()),'correction_render_seconds':times,'correction_total_seconds':float(sum(times)),'warning':'Experimental first-non-null delta class; no general overlap, finite-depth, MIS, medium or polarization proof. Linear sum is saved without clipping; PNG clips for display. Split noise cannot detect bias.'}
(out/'experimental-delta.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result),flush=True)
