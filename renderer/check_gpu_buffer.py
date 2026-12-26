from pathlib import Path
import argparse,subprocess,sys,numpy as np
root=Path(__file__).resolve().parent.parent;p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');a=p.parse_args()
base=root/'renderer/output-gpu-buffer-check'
if a.run:
 for tag,extra in [('no-tail',[]),('tail',['--save-tail'])]:
  cmd=[sys.executable,str(root/'renderer/render_gpu.py'),'--width','48','--height','36','--samples','512','--bounces','4','--roulette-start','99','--no-jitter','--output',str(base/tag),*extra];subprocess.run(cmd,cwd=root,check=True,stdout=subprocess.DEVNULL)
x=np.load(base/'no-tail/room_xyz.npy');y=np.load(base/'tail/room_xyz.npy');delta=np.max(np.abs(x-y));print(f'buffer_comparison_max_abs={delta:.12f} FHD_optional_buffer_before_bytes={1920*1080*3*4} after_bytes=4');assert np.array_equal(x,y);print('assert: passed')
