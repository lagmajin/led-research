from pathlib import Path
import argparse
import numpy as np
root=Path(__file__).resolve().parent.parent
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=root/'renderer/output-fhd160-8192-seed650/room_linear.npy');args=p.parse_args()
image=np.load(args.input,mmap_mode='r');mask=np.max(image,axis=2)>1.e-6;count=mask.sum();assert image.shape==(1080,1920,3) and np.isfinite(image).all() and count>0
negative=(np.any(image<0,axis=2)&mask);print(f'negative_any_count={negative.sum()} negative_any_percent={100*negative.sum()/count:.9f}')
for exposure in (2,4,8):
 over=(image*exposure)>1;anyclip=np.any(over,axis=2)&mask;allclip=np.all(over,axis=2)&mask
 print(f'exposure={exposure} scene_pixels={count} any_upper_clip={anyclip.sum()} any_clip_percent={100*anyclip.sum()/count:.9f} all_channels_clip={allclip.sum()}')
assert np.any(image[mask]*8>1);print('assert: passed')
