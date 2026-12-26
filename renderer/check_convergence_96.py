import argparse,subprocess,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent.parent
p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');args=p.parse_args()
directory=root/'renderer/output-bounce-study-96';seeds=[651,652,653,654]
if args.run:
 for seed in seeds:
  target=directory/str(seed)
  cmd=[sys.executable,str(root/'renderer/render_measured.py'),'--width','48','--height','36','--samples','96','--bounces','96','--seed',str(seed),'--save-depths','--light','area','--light-length','0.29845','--light-width','0.0127','--profile',str(root/'renderer/local-data/acuvivid.ies'),'--spd-file',str(root/'renderer/local-data/acuvivid.csv'),'--output',str(target)]
  result=subprocess.run(cmd,cwd=root,text=True,capture_output=True,check=True);print('seed',seed,'complete',flush=True)
arr=np.stack([np.load(directory/str(seed)/'depth_xyz.npy') for seed in seeds]);assert arr.shape==(4,97,36,48,3) and np.isfinite(arr).all() and np.all(arr>=0)
Y=arr[:,:,:,:,1].mean(axis=(2,3));cum=np.cumsum(Y,axis=1);reference=cum[:,-1];print('seed_count',len(seeds),'pixels',48*36,'spp',96,'reference_depth',96)
for k in [24,32,40,48,56,64,72,80,88,96]:
 y=cum[:,k];delta=reference-y;print(f'depth={k:2d} mean_Y={y.mean():.9f} tail_Y={delta.mean():.9f} tail_se={delta.std(ddof=1)/np.sqrt(len(seeds)):.9f} tail_percent={100*delta.mean()/reference.mean():.6f}')
cxyz=np.cumsum(arr.mean(axis=(2,3)),axis=1)
for k in (24,32,40,48,64,80,96):
 xyz=cxyz[:,k,:].mean(axis=0);xy=xyz[:2]/xyz.sum();print(f'depth={k:2d} mean_x={xy[0]:.9f} mean_y={xy[1]:.9f}')
per_pixel=np.cumsum(arr.mean(axis=0),axis=0);ref=per_pixel[96,:,:,1];mask=ref>0.001
for k in (32,40,48,56,64,72,80):
 ratio=(ref[mask]-per_pixel[k,:,:,1][mask])/ref[mask]
 print(f'pixel_depth={k} count={len(ratio)} median_percent={100*np.median(ratio):.9f} p95_percent={100*np.quantile(ratio,.95):.9f} max_percent={100*np.max(ratio):.9f}')
print('assert: passed')
