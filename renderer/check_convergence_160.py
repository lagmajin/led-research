import argparse,subprocess,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent.parent
p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');args=p.parse_args()
directory=root/'renderer/output-bounce-study-160';seeds=[651,652,653,654]
if args.run:
 for seed in seeds:
  target=directory/str(seed)
  cmd=[sys.executable,str(root/'renderer/render_measured.py'),'--width','48','--height','36','--samples','96','--bounces','160','--seed',str(seed),'--save-depths','--light','area','--light-length','0.29845','--light-width','0.0127','--profile',str(root/'renderer/local-data/acuvivid.ies'),'--spd-file',str(root/'renderer/local-data/acuvivid.csv'),'--output',str(target)]
  result=subprocess.run(cmd,cwd=root,text=True,capture_output=True,check=True);print('seed',seed,'complete',flush=True)
arr=np.stack([np.load(directory/str(seed)/'depth_xyz.npy') for seed in seeds]);assert arr.shape==(4,161,36,48,3) and np.isfinite(arr).all() and np.all(arr>=0)
Y=arr[:,:,:,:,1].mean(axis=(2,3));cum=np.cumsum(Y,axis=1);reference=cum[:,-1];print('seed_count',len(seeds),'pixels',48*36,'spp',96,'reference_depth',160)
for k in [48,64,80,96,104,112,120,128,144,160]:
 y=cum[:,k];delta=Y[:,k+1:].sum(axis=1);print(f'depth={k:3d} mean_Y={y.mean():.12f} tail_Y={delta.mean():.12e} tail_se={delta.std(ddof=1)/np.sqrt(len(seeds)):.12e} tail_percent={100*delta.mean()/reference.mean():.12e}')
cxyz=np.cumsum(arr.mean(axis=(2,3)),axis=1)
for k in (48,64,80,96,112,128,160):
 xyz=cxyz[:,k,:].mean(axis=0);xy=xyz[:2]/xyz.sum();print(f'depth={k:2d} mean_x={xy[0]:.9f} mean_y={xy[1]:.9f}')
per_pixel=np.cumsum(arr.mean(axis=0),axis=0);ref=per_pixel[160,:,:,1];mask=ref>0.001
for k in (48,64,80,96,104,112,120):
 ratio=arr.mean(axis=0)[k+1:,:,:,1].sum(axis=0)[mask]/ref[mask]
 print(f'pixel_depth={k} count={len(ratio)} median_percent={100*np.median(ratio):.12e} p95_percent={100*np.quantile(ratio,.95):.12e} max_percent={100*np.max(ratio):.12e}')
print('assert: passed')
