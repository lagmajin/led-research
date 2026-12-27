"""Analyze interleaved FHD RR3/RR5 runs against an independent noisy reference."""
from pathlib import Path
import json
import numpy as np

root=Path('renderer');records=json.loads((root/'output118-perf-pair.json').read_text());coef=np.array([.212671,.715160,.072169],dtype='float32')
ref=np.load(root/'output117-final/linear_mean.npy')@coef;mask=(ref>1e-5)&(ref<.02);scale=float(ref[mask].mean())
out={'mask_pixels':int(mask.sum()),'reference':'independent 16384 spp, still noisy','seed_order':[11861,11862,11863,11864]}
for depth in (5,3):
 images=np.stack([np.load(root/f'output118-pair-{depth}-{s}/room_linear.npy') for s in range(11861,11865)])
 y=images@coef;mean=y.mean(0);split=y[:2].mean(0)-y[2:].mean(0);times=[x['render_s'] for x in records if x['rr_depth']==depth]
 out[f'rr{depth}']={'render_s':times,'median_render_s':float(np.median(times)),'mean_relative_to_reference':float(mean[mask].mean()/scale-1),'rms_relative_to_reference':float(np.sqrt(np.mean((mean[mask]-ref[mask])**2))/scale),'two_pass_noise_proxy':float(np.sqrt(np.mean(split[mask]**2)/2))}
a={x['seed']:x['render_s'] for x in records if x['rr_depth']==5};b={x['seed']:x['render_s'] for x in records if x['rr_depth']==3};ratios=[b[s]/a[s] for s in sorted(a)]
out['rr3_over_rr5_time_ratios']=ratios;out['median_paired_time_ratio']=float(np.median(ratios));print(json.dumps(out,indent=2));(root/'output118-perf-pair-analysis.json').write_text(json.dumps(out,indent=2))
