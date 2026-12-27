"""FHD comparison: same physical source with and without assumed bent leads."""
from pathlib import Path
import json
import numpy as np
import office_realistic
import mitsuba as mi
from eye import encode,write_png

mi.set_variant('cuda_ad_spectral');root=Path('renderer');out=root/'output122-office';out.mkdir(exist_ok=True)
conditions={'leads':[('output120-first',12021),('output120-extra',12029)],'no_leads':[('output122-nolead-first',12221),('output122-nolead-extra',12229)]}
rows={};images={};groups={}
for kind,dirs in conditions.items():
 subsets=[];timings=[]
 for folder,seed in dirs:
  d=root/folder;meta=json.loads((d/'halogen114.json').read_text());p=json.loads((d/'profile.json').read_text())
  assert meta['capsule'] and meta['leads']==(kind=='leads') and meta['model']=='physical' and meta['integrator']=='ptracer' and meta['rr_depth']==3
  assert abs(meta['source_lm']-234.92463621319428)<1e-9 and p['width']==1920 and p['height']==1080 and p['spp']==1024
  frames=[np.load(d/f'pass-{seed+i}.npy') for i in range(8)];subsets.append(np.mean(np.stack(frames),axis=0,dtype=np.float64).astype('float32'));timings.extend(p['render_seconds'])
 groups[kind]=subsets;images[kind]=(subsets[0]+subsets[1])/2
 rows[kind]={'spp':16384,'render_seconds':timings,'total_render_seconds':float(sum(timings)),'mean_rgb':images[kind].mean((0,1),dtype=np.float64).tolist()}
reference=(images['leads']+images['no_leads'])/2;y=np.einsum('ijk,k->ij',reference,[.2126,.7152,.0722]);mask=(y>1e-5)&(y<.02)
for kind in conditions:
 a,b=groups[kind];rows[kind]['split_noise_rms_rgb']=float(np.sqrt(np.mean(((a-b)[mask]**2)/4)))
diff=images['leads']-images['no_leads'];rms=float(np.sqrt(np.mean(diff[mask]**2)));mean_delta=diff.mean((0,1),dtype=np.float64).tolist()
den=mi.OptixDenoiser(input_size=mi.ScalarVector2u(1920,1080))
for kind,image in images.items():
 np.save(out/f'{kind}-linear.npy',image);write_png(out/f'{kind}-raw.png',encode(np.maximum(image,0),20.))
 smooth=np.asarray(den(mi.Bitmap(np.maximum(image,0)*20))).astype('float32')/20
 write_png(out/f'{kind}-denoised.png',encode(np.maximum(smooth,0),20.))
result={'mask_pixels':int(mask.sum()),'conditions':rows,'rms_difference_rgb':rms,'mean_rgb_difference_leads_minus_no_leads':mean_delta,'warning':'Independent seeds and scene timings, not a fixed-time or paired-seed test. Linear split noise measures variance, not physical correctness. Camera-side specular paths may be missing; OptiX images are display-only.'}
(out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result),flush=True)
