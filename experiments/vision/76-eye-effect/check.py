"""Compare equal-illuminance tube profiles under CIE glare model (NumPy only)."""
import numpy as np
A=25.;p=.5;F=1+(A/62.5)**4

def cie(theta):
 return 10/theta**3+F*(5/theta**2+.1*p/theta)+.0025*p

def integrate(d,h,orientation,N):
 t=((np.arange(N)+.5)*2/N-1)*h
 theta=np.hypot(d,t) if orientation=='tangent' else d+t
 uniform=cie(theta);weight=1.5*(1-(t/h)**2)
 return np.array([np.mean(uniform),np.mean(uniform*weight),np.mean(weight)])

print('d_deg half_deg orientation uniform_cd_m2 dimmed_ends_cd_m2 end_dimming_delta_percent midpoint8_error_percent midpoint8_normalized_error_percent')
for d,h in ((2,.25),(2,1.),(2,1.5),(5,1.5)):
 for orientation in ('tangent','radial'):
  uniform,taper,weight=integrate(d,h,orientation,131072)
  u2,t2,w2=integrate(d,h,orientation,262144)
  u8,t8,w8=integrate(d,h,orientation,8)
  assert abs(taper/t2-1)<1e-8 and abs(uniform/u2-1)<1e-8
  assert abs(weight-1)<1e-9
  assert (taper>uniform) if orientation=='tangent' else (taper<uniform)
  print(f'{d:.2f} {h:.2f} {orientation} {uniform:.9f} {taper:.9f} {100*(taper/uniform-1):+.9f} {100*(t8/taper-1):+.9f} {100*(t8/w8/taper-1):+.9f}')
print('all_angles_in_CIE_range profile_integrals_equal target_1_lx: passed')
