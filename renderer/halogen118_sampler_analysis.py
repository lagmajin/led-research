"""Same-spp FHD sampler comparison against a separate noisy reference."""
from pathlib import Path
import argparse,json
import numpy as np
from eye import encode,write_png

args=argparse.ArgumentParser();args.add_argument('--folder',default='output118-ld1024');args.add_argument('--seed',type=int,default=11821);args.add_argument('--label',default='ldsampler');a=args.parse_args()
p=Path('renderer');coef=np.array([.212671,.715160,.072169],dtype='float32')
def stack(folder,start):return np.stack([np.load(p/folder/f'pass-{s}.npy') for s in range(start,start+8)])
ind=stack('output117-fhd',11721);ref=stack('output117-extra',11729);low=stack(a.folder,a.seed)
yr=(ref@coef).mean(0);mask=(yr>1e-5)&(yr<.02);scale=float(yr[mask].mean())
def metrics(arr):
 y=arr@coef;mean=y.mean(0);half=y[:4].mean(0)-y[4:].mean(0)
 return {'reference_rms_normalized':float(np.sqrt(np.mean((mean[mask]-yr[mask])**2))/scale),'relative_mean_vs_reference':float(mean[mask].mean()/scale-1),'four_pass_noise_proxy':float(np.sqrt(np.mean(half[mask]**2)/2)),'seed_region_means':[float(q[mask].mean()) for q in y]}
profiles=[json.loads((p/folder/'profile.json').read_text())['render_seconds'] for folder in ('output117-fhd',a.folder)]
result={'mask_pixels':int(mask.sum()),'reference':'8 independent seed images; itself noisy','reference_mean_y':scale,'independent':metrics(ind),a.label:metrics(low),'independent_render_s':profiles[0],f'{a.label}_render_s':profiles[1],'note':'8192 spp per estimate; reference is independent of both; no ground truth; OptiX excluded'}
print(json.dumps(result,indent=2));(p/a.folder/'comparison.json').write_text(json.dumps(result,indent=2))
write_png(p/a.folder/'independent-8192.png',encode(np.maximum(ind.mean(0),0),20.))
