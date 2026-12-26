"""Fraunhofer pupil diffraction with quadratic defocus; numpy only."""
import numpy as np
WAVELENGTH=550e-9
ARCSEC=180/np.pi*3600
N=192
PAD=8
size=N*PAD
coords=np.arange(size,dtype=np.int32)-size//2
r2=(coords[:,None]**2+coords[None,:]**2).ravel()
radius_idx=np.arange(size//2-N//2,size//2+N//2)
px=(np.arange(N)+.5-N/2)/N
xx,yy=np.meshgrid(px,px)
rr=xx*xx+yy*yy
pupil=rr<=.25
ideal=pupil.sum()**2

def psf(dmm,defocus):
 d=dmm*1e-3
 phase=np.pi*defocus*d*d/WAVELENGTH*rr
 aperture=pupil*np.exp(1j*phase)
 a=np.zeros((size,size),np.complex128)
 a[np.ix_(radius_idx,radius_idx)]=aperture
 intensity=np.abs(np.fft.fftshift(np.fft.fft2(a)))**2
 energy=intensity.sum()
 # Discrete Parseval for unnormalized forward FFT.
 assert np.isclose(energy,size*size*pupil.sum(),rtol=1e-12)
 strehl=intensity[size//2,size//2]/ideal
 hist=np.bincount(r2,weights=intensity.ravel())
 target=np.searchsorted(np.cumsum(hist),.8*energy)
 theta=np.sqrt(target)*WAVELENGTH/(PAD*d)*ARCSEC
 return theta,strehl,intensity
print('d_mm power_D radius80_arcsec strehl analytic_strehl')
for power in (0.,.25,.5):
 for dmm in (1.,2.,3.,4.,6.,8.):
  r,s,_=psf(dmm,power)
  t=np.sinc(power*(dmm*1e-3)**2/(8*WAVELENGTH))**2
  assert abs(s-t)<.003
  print(f'{dmm:.1f} {power:.2f} {r:.9f} {s:.9f} {t:.9f}')
# Conjugated symmetric pupil has inverted intensity, equal radial distribution.
rp,sp,ip=psf(3.,.5);rm,sm,im=psf(3.,-.5)
assert rp==rm and np.isclose(sp,sm,atol=1e-12)
# Fourfold linear scaling of angular size at fixed dimensionless defocus.
r1,_,_=psf(2.,.5);r2v,_,_=psf(4.,.125)
assert np.isclose(r1/r2v,2.,rtol=1e-12)
# Independent energy-weighted sampling of pixels from the calculated PSF.
rng=np.random.default_rng(727272);a=ip.ravel();prob=a/a.sum();k=200000
indices=rng.choice(a.size,size=k,p=prob)
threshold=(rp/(WAVELENGTH/(PAD*.003)*ARCSEC))**2
success=(r2[indices]<=threshold+1.e-7);expected=prob[r2<=threshold+1.e-7].sum()
se=np.sqrt(expected*(1-expected)/k)
assert abs(success.mean()-expected)<5*se
print(f'monte_carlo_encircled n {k} expected {expected:.9f} observed {success.mean():.9f} stderr {se:.9f} seed 727272')
print(f'opposite_defocus_equal radius_arcsec {rp:.9f} strehl {sp:.9f}')
print(f'scaled_dimensionless_defocus radius_ratio {r1/r2v:.9f}; discrete_pupil {N} pad {PAD} passed')
# Grid refinement: a selected case only; all use the same zero-padding factor.
def refinement(n,dmm,power):
 nfft=n*PAD;x=(np.arange(n)+.5-n/2)/n;xx,yy=np.meshgrid(x,x);q=xx*xx+yy*yy;inside=q<=.25;d=dmm*1e-3
 field=np.zeros((nfft,nfft),np.complex128);st=nfft//2-n//2;field[st:st+n,st:st+n]=inside*np.exp(1j*np.pi*power*d*d/WAVELENGTH*q)
 intensity=np.abs(np.fft.fftshift(np.fft.fft2(field)))**2
 axis=np.arange(nfft,dtype=np.int32)-nfft//2;bins=(axis[:,None]**2+axis[None,:]**2).ravel();h=np.bincount(bins,weights=intensity.ravel());j=np.searchsorted(np.cumsum(h),.8*intensity.sum())
 return np.sqrt(j)*WAVELENGTH/(PAD*d)*ARCSEC,intensity[nfft//2,nfft//2]/inside.sum()**2
print('refinement_one_case diameter_mm 3 defocus_D 0.25 padding 8')
for grid in (96,192,384):
 r,s=refinement(grid,3.,.25);print(f'grid {grid} radius80_arcsec {r:.9f} strehl {s:.9f}')
 assert abs(r-83.760913474)<2.0 and abs(s-.386978603)<.003
