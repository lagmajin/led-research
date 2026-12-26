"""Spatial center-surround response under a uniform veiling source."""
import numpy as np
rng=np.random.default_rng(717171)
N=4096;length=8.;dx=length/N;x=np.arange(N)*dx
sc=.03;ss=.12;background=10.;contrast=.1;veil=10.
r=np.minimum(np.arange(N),N-np.arange(N))*dx
def kernel(s):
 g=np.exp(-.5*(r/s)**2);return g/g.sum()
H=np.fft.rfft(kernel(sc)-kernel(ss));freq=np.fft.rfftfreq(N,dx)
a=2*np.pi**2*sc**2;b=2*np.pi**2*ss**2
fstar=np.sqrt(np.log(b/a)/(b-a))
print('f_cycles_per_degree analytic_gain periodic_gain normalized_no_veil normalized_veil')
for f in [0.,.125,.5,1.,2.,4.,8.,16.]:
 k=int(round(f*length));g=np.exp(-a*f*f)-np.exp(-b*f*f);observed=H[k].real
 assert abs(g-observed)<1e-11
 phase=rng.uniform(0,2*np.pi);lum=background*(1+contrast*np.cos(2*np.pi*f*x+phase));filtered=np.fft.irfft(np.fft.rfft(lum)*(H),n=N)
 shifted=np.fft.irfft(np.fft.rfft(lum+veil)*H,n=N)
 assert np.max(np.abs(filtered-shifted))<1e-12
 no=contrast*g;yes=contrast*g*background/(background+veil)
 print(f'{f:6.3f} {g:.9f} {observed:.9f} {no:.9f} {yes:.9f}')
print(f'peak_frequency {fstar:.9f} peak_gain {np.exp(-a*fstar*fstar)-np.exp(-b*fstar*fstar):.9f}')
assert np.allclose(H[0],0,atol=1e-14)
# A discrete impulse / edge truncated outside the image without boundary correction.
# Convolution with an all-one half-plane has analytic continuous value Phi(x/sc)-Phi(x/ss).
# Explicit discrete zero padding demonstrates finite image boundary response.
signal=np.ones(256);rc=np.arange(-128,129)*dx
k1=np.exp(-.5*(rc/sc)**2);k1/=k1.sum();k2=np.exp(-.5*(rc/ss)**2);k2/=k2.sum()
response=np.convolve(signal,k1-k2,mode='same')
print('constant_input_zero_boundary peak_abs',f'{np.max(np.abs(response)):.9f}','left_edge',f'{response[0]:.9f}')
assert np.max(np.abs(response))>.1
print('seed 717171 phases 8 assert: passed')
