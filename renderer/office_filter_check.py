"""Compare CUDA Gaussian filter to NumPy ideal formula over the support."""
import numpy as np
import office_realistic
import mitsuba as mi
mi.set_variant('cuda_ad_spectral');f=mi.load_dict({'type':'gaussian','stddev':.6});x=np.linspace(-2.4,2.4,4097);gpu=np.asarray(f.eval(mi.Float(x)));ref=np.maximum(np.exp(-.5*(x/.6)**2)-np.exp(-8),0);err=np.max(np.abs(gpu-ref));print('gaussian_GPU_samples',len(x),'max_abs_error',f'{err:.12e}','radius',f'{f.radius():.9f}');assert err<2e-6
print('assert: passed; frequency response of ideal continuous model is separate')
