import numpy as np

# Uniform circular pupil: normalized Fraunhofer amplitude using the exact
# one-dimensional chord integral; midpoint quadrature in aperture coordinate.
N=8192
u=(np.arange(N)+.5)*2/N-1
pupil_weight=np.sqrt(1-u*u);pupil_weight/=pupil_weight.sum()
def amplitude(x):
    x=np.atleast_1d(np.asarray(x,float));return np.cos(x[:,None]*u[None,:])@pupil_weight
def airy(theta_rad, wavelength_nm, pupil_mm):
    x=np.pi*(pupil_mm*1e-3)*np.asarray(theta_rad)/(wavelength_nm*1e-9)
    return amplitude(x)**2
# Airy first zero from the aperture integral, independently of 1.22 λ / D.
lo,hi=3.5,4.1
assert amplitude(lo)[0]>0 and amplitude(hi)[0]<0
for _ in range(40):
    mid=(lo+hi)/2
    if amplitude(mid)[0]>0:lo=mid
    else:hi=mid
zero=(lo+hi)/2
print('AIRY first_zero_dimensionless=%.8f relative_to_3.83170597=%.3g'%(zero,(zero/3.8317059702-1)))
print('pupil_mm wavelength_nm radius_arcmin radius_retina_um pix_per_radius_60deg_1080')
arcmin_per_rad=180*60/np.pi
for d in [2.,4.,6.]:
    for lam in [450.,555.,650.]:
        theta=(zero/np.pi)*(lam*1e-9)/(d*1e-3)
        print('%.0f %.0f %.6f %.6f %.6f'%(d,lam,theta*arcmin_per_rad,theta*.017*1e6,theta*arcmin_per_rad/(60*60/1080)))
# Resolve two equal incoherent sources at 1 arcminute separation, 555 nm.
print('TWO_EQUAL_INCOHERENT_POINTS separation_arcmin=1 wavelength_nm=555')
print('pupil_mm center_over_peak peak_position_arcmin')
sep=1./arcmin_per_rad
positions=np.linspace(0,1.5*sep,601)
for d in [2.,4.,6.]:
    intensity=airy(positions-sep/2,555,d)+airy(positions+sep/2,555,d)
    k=int(np.argmax(intensity)); print('%.0f %.6f %.6f'%(d,intensity[0]/intensity[k],positions[k]*arcmin_per_rad))
    assert intensity[0]<=intensity[k]+1e-14
print('POINT_SAMPLED_AT_NEAREST_CENTER FOV=60deg height=1080 pupil_mm=4 wavelength_nm=555')
print('subpixel_offset center_sample_intensity')
for offset in [0.,0.25,0.5]:
    theta=offset*(60.*60./1080.)/arcmin_per_rad
    print('%.2f %.8f'%(offset,airy(np.array([theta]),555,4)[0]))
assert abs(zero-3.8317059702)<2e-5
assert np.allclose(airy(np.array([0.]),555,4),1,atol=1e-14)
assert airy(np.array([(zero/np.pi)*555e-9/.004]),555,4)[0]<1e-14
sample_theta=np.linspace(0,8e-4,100)
scale_error=np.max(np.abs(airy(sample_theta,450,2)-airy(sample_theta,675,3)))
print('scaling_identity_max_abs=%.3e'%scale_error)
assert scale_error<1e-13
print('assert: passed')
