from pathlib import Path
import sys,tempfile,time
sys.path.insert(0,tempfile.gettempdir()+'/mitsuba-rgltest')
import numpy as np,mitsuba as mi
from eye import write_png,encode
mi.set_variant('cuda_ad_spectral');root=Path(__file__).parent
for name,files in [('measured',['output-measured83-ies','output-measured83-ies-seed2']),('lambert',['output-measured83-lambert'])]:
 x=np.mean([np.load(root/f/'room_linear.npy') for f in files],axis=0,dtype=np.float64).astype(np.float32);h,w,_=x.shape;d=mi.OptixDenoiser(input_size=mi.ScalarVector2u(w,h));t=time.perf_counter();z=np.asarray(d(mi.Bitmap(np.maximum(x,0)*1000))).astype(np.float32)/1000;print(name,'denoise_s',time.perf_counter()-t,flush=True);np.save(root/f'output-measured83-{name}-denoised.npy',z);write_png(root/f'output-measured83-{name}-denoised.png',encode(np.maximum(z,0),1000))
