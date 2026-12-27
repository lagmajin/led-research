"""Compare FHD conditional splitting in linear RGB; no firefly clamping."""
from pathlib import Path
import argparse,json
import numpy as np
import office_realistic
from eye import encode,write_png

p=argparse.ArgumentParser();p.add_argument('--seed-start',type=int,default=12381);p.add_argument('--output',type=Path,default=Path('renderer/output123-split-final'));a=p.parse_args()
root=Path('renderer');out=a.output;out.mkdir(exist_ok=True)
base=np.load(root/'output122-office/leads-linear.npy');y=np.einsum('ijk,k->ij',base,[.2126,.7152,.0722]);mask=(y>1e-5)&(y<.02)
rows={};pass_y={};group_map={};equal_groups={};block_times={};pass_times={}
for splits in (1,4):
 frames=[];times=[];block_times[splits]=[];pass_y[splits]=[]
 for seed in range(a.seed_start,a.seed_start+16,4):
  folder=root/f'output123-pair-{splits}-{seed}';profile=json.loads((folder/'profile.json').read_text());meta=json.loads((folder/'camera-delta.json').read_text());spp=1024 if splits==1 else 640
  assert meta['inner_splits']==splits and meta['max_depth']==16 and meta['rr_depth']==3 and profile['spp']==spp and profile['width']==1920 and profile['height']==1080
  for s in range(seed,seed+4):
   image=np.load(folder/f'pass-{s}.npy');assert image.shape==(1080,1920,4) and np.isfinite(image).all() and np.max(image[:,:,3])==0
   rgb=image[:,:,:3].copy();frames.append(rgb);pass_y[splits].append(float(np.einsum('ijk,k->',rgb,[.2126,.7152,.0722],optimize=True)/(1920*1080)))
  times+=profile['render_seconds'];block_times[splits].append(float(sum(profile['render_seconds'])))
 groups=[np.mean(np.stack(frames[i:i+4]),axis=0,dtype=np.float64).astype('float32') for i in (0,4,8,12)]
 group_map[splits]=groups
 count=10 if splits==1 else 16
 equal_groups[splits]=[np.mean(np.stack(frames[i:i+2]),axis=0,dtype=np.float64).astype('float32') for i in range(0,count,2)]
 pass_times[splits]=times
 mean=sum(groups)/4;delta=((groups[0]+groups[1])-(groups[2]+groups[3]))/2
 full_noise=float(np.sqrt(np.mean(delta**2/4)));masked_noise=float(np.sqrt(np.mean(delta[mask]**2/4)))
 np.save(out/f'correction-{splits}.npy',mean);np.save(out/f'sum-{splits}.npy',base+mean)
 write_png(out/f'sum-{splits}.png',encode(np.maximum(base+mean,0),20.));write_png(out/f'correction-{splits}.png',encode(np.maximum(mean,0),20.))
 rows[str(splits)]={'camera_spp':spp*16,'inner_splits':splits,'conditional_inner_samples_nominal':spp*16*splits,'render_seconds':times,'total_render_seconds':float(sum(times)),'linear_rgb_mean':mean.mean((0,1),dtype=np.float64).tolist(),'split_noise_rms_all':full_noise,'split_noise_rms_masked':masked_noise,'nonzero_pixels':int(np.count_nonzero(np.any(mean!=0,axis=2))),'pass_luminance_means':pass_y[splits]}
def group_noise(groups,mask=None):
 values=np.stack(groups).astype('float64');variance=np.var(values,axis=0,ddof=1)/len(groups)
 return float(np.sqrt(np.mean(variance if mask is None else variance[mask])))
g1=group_map[1][:3];g4=group_map[4];n1=group_noise(g1);n4=group_noise(g4)
write_png(out/'sum-1-near.png',encode(np.maximum(base+sum(g1)/3,0),20.))
matched={'single_camera_spp':12288,'split_camera_spp':10240,'single_seconds':sum(block_times[1][:3]),'split_seconds':sum(block_times[4]),'single_group_noise_rms':n1,'split_group_noise_rms':n4,'noise_ratio':n4/n1,'method':'independent 4-pass group sample variance divided by group count; first three single groups vs all four split groups'}
e1=equal_groups[1];e4=equal_groups[4];en1=group_noise(e1);en4=group_noise(e4)
write_png(out/'sum-1-equal.png',encode(np.maximum(base+sum(e1)/len(e1),0),20.))
equal={'camera_spp_both':10240,'single_seconds':sum(pass_times[1][:10]),'split_seconds':sum(pass_times[4]),'single_group_noise_rms':en1,'split_group_noise_rms':en4,'noise_ratio':en4/en1,'method':'independent 2-pass group sample variance divided by group count; first ten single passes vs all sixteen split passes'}
diff=np.array(pass_y[4])-np.array(pass_y[1]);result={'width':1920,'height':1080,'mask_pixels':int(mask.sum()),'results':rows,'time_ratio_split_to_single':rows['4']['total_render_seconds']/rows['1']['total_render_seconds'],'noise_ratio_all_split_to_single':rows['4']['split_noise_rms_all']/rows['1']['split_noise_rms_all'],'noise_ratio_masked_split_to_single':rows['4']['split_noise_rms_masked']/rows['1']['split_noise_rms_masked'],'near_time_comparison':matched,'equal_camera_spp_comparison':equal,'paired_pass_luminance_difference_mean':float(diff.mean()),'paired_pass_luminance_difference_se':float(diff.std(ddof=1)/np.sqrt(len(diff))),'warning':'Split means are conditional on camera path; current delta partition is experimental. Same seed is not bitwise path identity when spp differs. Noise is not bias, and rare fireflies make it unstable. Times include JIT/readback; no scene setup.'}
(out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result),flush=True)
