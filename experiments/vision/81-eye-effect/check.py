"""Spatially varying adaptation under global exposure; NumPy only."""
import numpy as np
rng=np.random.default_rng(818181)
n=4096;x=np.arange(n)*8/n;freq=np.fft.fftfreq(n,d=8/n)
def filt(signal,sigma):
 return np.fft.ifft(np.fft.fft(signal)*np.exp(-2*np.pi**2*sigma**2*freq**2)).real
phase=rng.uniform(0,2*np.pi);base=np.where(x<4,10.,100.);L=base+2*np.sin(2*np.pi*4*x+phase)
eps=1.;K=filt(L,.03)-filt(L,.12);A=filt(L,.3)
assert A.min()>0
ref=K/(eps+A)
region1=(x>1)&(x<3);region2=(x>5)&(x<7)
print('exposure local_ratio_low local_ratio_high global_ratio max_equivalence_error global_RMSE global_max_abs_error')
for k in (0.25,0.5,1.,2.,5.,10.):
 A_k=filt(k*L,.3);K_k=filt(k*L,.03)-filt(k*L,.12);direct=K_k/(eps+A_k);shared=k*K/(eps+k*A)
 gain=k*(eps+A)/(eps+k*A);global_gain=k*(eps+np.mean(L))/(eps+k*np.mean(L));approx=ref*global_gain
 err=np.max(np.abs(direct-shared));assert err<1e-12
 assert np.allclose(direct,ref*gain,rtol=1e-10,atol=1e-12)
 print(f'{k:.2f}',f'{gain[region1].mean():.9f}',f'{gain[region2].mean():.9f}',f'{global_gain:.9f}',f'{err:.3e}',f'{np.sqrt(np.mean((approx-direct)**2)):.9f}',f'{np.max(np.abs(approx-direct)):.9f}')
# Finite precision is an empirical result; condition and input stay fixed.
k=10.;f32=lambda v:np.asarray(v,dtype=np.float32);low=f32(k)*f32(K)/(f32(eps)+f32(k)*f32(A));high=k*K/(eps+k*A);err=float(np.max(np.abs(low.astype(float)-high)));print('float32_max_abs_error_vs_float64',f'{err:.9e}','finite_input',bool(np.isfinite(low).all()));assert err<1e-6
print('seed 818181 periodic_4096 gaussian_filters_3 exposures_6 naive_convolutions 18 shared_convolutions 3');assert abs((10*(1+10)/(1+10*10))-(10*(1+100)/(1+10*100)))>.08
