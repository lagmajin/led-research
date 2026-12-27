"""Combine 16 RR5 and 16 RR3 independent FHD passes of the same scene."""
from pathlib import Path
import json
import numpy as np
import office_realistic
import mitsuba as mi
from eye import encode,write_png

root=Path('renderer');out=root/'output118-final';out.mkdir(exist_ok=True)
old=np.stack([np.load(root/'output117-final'/f'pass-{s}.npy') for s in range(11721,11737)])
new=np.stack([np.load(root/('output118-rr3' if s<11849 else 'output118-rr3-extra')/f'pass-{s}.npy') for s in range(11841,11857)])
for folder in ('output117-fhd','output117-extra','output118-rr3','output118-rr3-extra'):
 meta=json.loads((root/folder/'halogen114.json').read_text());profile=json.loads((root/folder/'profile.json').read_text())
 assert meta['model']=='physical' and meta['spectrum']=='gamma-chart' and meta['mirror']=='nist-al'
 assert meta['inner_top_radius_mm']==6.5 and meta['mirror_facets']==24 and meta['tilt_deg']==5.0 and abs(meta['source_lm']-234.92463621319428)<1e-7
 assert profile['width']==1920 and profile['height']==1080 and profile['spp']==1024 and len(profile['render_seconds'])==8
 if folder.startswith('output118'): assert meta['rr_depth']==3
 else: assert meta.get('rr_depth',5)==5
mean_old=old.mean(0);mean_new=new.mean(0);combined=(mean_old+mean_new)*.5
np.save(out/'linear_mean.npy',combined.astype('float32'))
coef=np.array([.212671,.715160,.072169],dtype='float32');yo=old@coef;yn=new@coef
avg=(yo.mean(0)+yn.mean(0))*.5;mask=(avg>1e-5)&(avg<.02)
old_half=yo[:8].mean(0)-yo[8:].mean(0);new_half=yn[:8].mean(0)-yn[8:].mean(0)
old_noise=float(np.sqrt(np.mean(old_half[mask]**2)/4));new_noise=float(np.sqrt(np.mean(new_half[mask]**2)/4))
mixed_noise=float(np.sqrt(np.mean((yo.mean(0)[mask]-yn.mean(0)[mask])**2)/4))
old_region=np.array([q[mask].mean() for q in yo]);new_region=np.array([q[mask].mean() for q in yn])
se=float(np.sqrt(old_region.var(ddof=1)/16+new_region.var(ddof=1)/16));diff=float(new_region.mean()-old_region.mean())
info={'mask_pixels':int(mask.sum()),'mask':'32-seed mean Y in (1e-5,.02), data-dependent','rr5_16384_noise_proxy':old_noise,'rr3_16384_noise_proxy':new_noise,'combined_32768_noise_proxy':mixed_noise,'combined_to_rr5_noise_ratio':mixed_noise/old_noise,'rr3_minus_rr5_region_mean':diff,'region_mean_standard_error':se,'region_mean_difference_in_se':diff/se,'note':'split differences estimate noise; combined uses one RR5 and one RR3 estimate; no independent 32768 spp reference'}
print(json.dumps(info,indent=2));(out/'noise.json').write_text(json.dumps(info,indent=2))
write_png(out/'raw.png',encode(np.maximum(combined,0),20.));write_png(out/'rr3-16384.png',encode(np.maximum(mean_new,0),20.));write_png(out/'rr5-16384.png',encode(np.maximum(mean_old,0),20.))
mi.set_variant('cuda_ad_spectral');h,w,_=combined.shape;den=mi.OptixDenoiser(input_size=mi.ScalarVector2u(w,h))
smoothed=np.asarray(den(mi.Bitmap(np.maximum(combined,0).astype('float32')*20))).astype('float32')/20
np.save(out/'denoised_linear.npy',smoothed);write_png(out/'denoised.png',encode(np.maximum(smoothed,0),20.))
