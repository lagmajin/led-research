from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
names=['output-fhd-tail160-seed680','output-fhd-tail160-seed681']
img=np.stack([np.load(p/name/'room_xyz.npy',mmap_mode='r')[:,:,1] for name in names]);tail=np.stack([np.load(p/name/'tail_xyz.npy',mmap_mode='r')[:,:,1] for name in names]);assert img.shape==tail.shape==(2,1080,1920) and np.all(tail>=0) and np.isfinite(img).all() and np.isfinite(tail).all()
y=img.mean(axis=(1,2),dtype=np.float64);ty=tail.mean(axis=(1,2),dtype=np.float64);ratio=100*ty.mean()/y.mean();mask=(img.min(axis=0)>.005)&(img.max(axis=0)<.15);pix=100*tail.mean(axis=0,dtype=np.float64)[mask]/img.mean(axis=0,dtype=np.float64)[mask]
print(f'FHD_count={mask.sum()} mean_Y={y.mean():.12f} tail_after96_Y={ty.mean():.12e} tail_ratio_percent={ratio:.12e} tail_seed_se={ty.std(ddof=1)/np.sqrt(2):.12e}')
print(f'FHD_pixel_tail_after96_median_percent={np.median(pix):.12e} p95_percent={np.quantile(pix,.95):.12e} max_percent={np.max(pix):.12e}')
# Individually accumulated tails preserve small contributions that subtracting
# two float32 totals can round away; this does not bound paths beyond 160.
assert 0<ratio<.1;print('assert: passed')
