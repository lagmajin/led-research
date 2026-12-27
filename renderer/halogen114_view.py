"""Create fixed-exposure FHD inspection images without changing linear data."""
from pathlib import Path
import argparse
import numpy as np
import office_realistic
import mitsuba as mi
from eye import encode, write_png

p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,required=True); p.add_argument('--seed',type=int,default=11401); p.add_argument('--passes',type=int,default=4); p.add_argument('--exposure',type=float,default=20.); a=p.parse_args()
mi.set_variant('cuda_ad_spectral')
frames=[np.load(a.input/f'pass-{a.seed+i}.npy',mmap_mode='r') for i in range(a.passes)]
mean=sum(np.asarray(x,dtype=np.float64) for x in frames)/len(frames)
np.save(a.input/'linear_mean.npy',mean.astype('float32'))
write_png(a.input/'raw.png',encode(np.maximum(mean,0),a.exposure))
h,w,_=mean.shape
den=mi.OptixDenoiser(input_size=mi.ScalarVector2u(w,h))
denoised=np.asarray(den(mi.Bitmap(np.maximum(mean,0).astype('float32')*a.exposure))).astype('float32')/a.exposure
np.save(a.input/'denoised_linear.npy',denoised)
write_png(a.input/'denoised.png',encode(np.maximum(denoised,0),a.exposure))
np.save(a.input/'sampling_difference.npy',np.asarray(frames[0],dtype=np.float32)-np.asarray(frames[-1],dtype=np.float32))
print('Saved raw, denoised and signed seed difference; OptiX is display-only and may alter details.')
