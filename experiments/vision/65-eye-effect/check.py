import numpy as np

# A 17 mm thin-lens reference, disk aperture, no diffraction or other aberrations.
rng=np.random.default_rng(65065)
f0=0.017
minutes=180*60/np.pi
N=200000
u=rng.random(N);v=rng.random(N);x=np.sqrt(u)*np.cos(2*np.pi*v);y=np.sqrt(u)*np.sin(2*np.pi*v)
r=np.sqrt(x*x+y*y)
print("pupil_mm delta_D blue_f_mm blur_diameter_arcmin analytic_rms_arcmin ray_rms_arcmin")
for pupil in (2.,4.,6.):
 for delta in (.5,1.,1.87):
  D=pupil*1e-3;f1=1/(1/f0+delta)
  # Ray intersection at retina b=f0. Angular size uses the paraxial b coordinate.
  radius=(D/2)*(f0/f1-1)*r/f0
  rms=np.sqrt(np.mean(radius**2))*minutes
  expected=D*delta/(2*np.sqrt(2))*minutes
  diameter=D*delta*minutes
  assert abs(rms-expected)<0.005*expected
  assert np.isclose(D*(f0/f1-1)/f0,D*delta,rtol=1e-12)
  print(f"{pupil:8.1f} {delta:7.2f} {1000*f1:9.6f} {diameter:22.9f} {expected:20.9f} {rms:14.9f}")
print(f"rms_ray_count={N} seed=65065")
print("assert: passed")
