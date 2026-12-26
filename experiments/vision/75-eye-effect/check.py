"""CIE point glare function integrated over two ideal angular line orientations."""
import numpy as np

age=25.; p=.5; factor=1+(age/62.5)**4
# f(theta) in cd m^-2 per lx; theta is measured in degrees.
def glare(theta):
 return 10/theta**3 + factor*(5/theta**2+.1*p/theta)+.0025*p

def analytic(d,h,orientation):
 if orientation=='tangent':
  a1=np.arcsinh(h/d)/h
  a2=np.arctan(h/d)/(h*d)
  a3=1/(d*d*np.sqrt(d*d+h*h))
 else:
  a1=np.log((d+h)/(d-h))/(2*h)
  a2=1/(d*d-h*h)
  a3=d/(d*d-h*h)**2
 return 10*a3+factor*(5*a2+.1*p*a1)+.0025*p

def numeric(d,h,orientation,n):
 s=np.linspace(-h,h,n+1)
 r=np.hypot(d,s) if orientation=='tangent' else d+s
 return np.trapezoid(glare(r),s)/(2*h)

print('d_deg half_deg orientation point_cd_m2 line_cd_m2 point_error_pct midpoint8_error_pct')
for d in (2.,5.,10.):
 for h in (.25,1.,1.5):
  for orientation in ('tangent','radial'):
   exact=analytic(d,h,orientation);fine=numeric(d,h,orientation,131072);coarse=numeric(d,h,orientation,65536)
   assert abs(exact-fine)/exact<1e-8 and abs(coarse-fine)/exact<1e-7
   t=(np.arange(8)+.5)*2*h/8-h
   q=np.hypot(d,t) if orientation=='tangent' else d+t
   m=np.mean(glare(q));point=glare(d)
   print(f'{d:.2f} {h:.2f} {orientation:7s} {point:.9f} {exact:.9f} {100*(point/exact-1):+.6f} {100*(m/exact-1):+.6f}')
   assert (exact<point if orientation=='tangent' else exact>point)
print('all angles in (0.1,100) degrees; analytic vs trapezoid and ordering passed')
