from pathlib import Path
import argparse,subprocess,sys,numpy as np
root=Path(__file__).resolve().parent.parent
p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');args=p.parse_args()
if args.run:
 for depth in (96,160):
  target=root/f'renderer/output-gpu-tail160-depth{depth}';cmd=[sys.executable,str(root/'renderer/render_gpu.py'),'--width','48','--height','36','--samples','512','--bounces',str(depth),'--seed','672','--roulette-start','999','--no-jitter','--tail-after','96','--save-tail','--output',str(target)]
  subprocess.run(cmd,cwd=root,check=True,stdout=subprocess.DEVNULL)
a=np.load(root/'renderer/output-gpu-tail160-depth96/room_xyz.npy');b=np.load(root/'renderer/output-gpu-tail160-depth160/room_xyz.npy');tail=np.load(root/'renderer/output-gpu-tail160-depth160/tail_xyz.npy');err=np.abs((b-a)-tail)
print(f'tail_mean_Y={tail[:,:,1].mean():.12e} subtraction_max_abs={err.max():.12e} subtraction_rms_abs={np.sqrt(np.mean(err**2)):.12e}');assert np.isfinite(tail).all() and np.all(tail>=0) and err.max()<1e-8;print('assert: passed')
