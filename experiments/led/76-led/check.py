"""Spatial-spectral correlation of two hypothetical Lambertian LED dies."""
import numpy as np
w=np.arange(380.,781.)
def g(mu,sig):
 z=(w-mu)/sig; f=np.exp(-.5*z*z);return f/np.trapezoid(f,w)
def xbar(l):
 t1=(l-442.0)*np.where(l<442.0,.0624,.0374);t2=(l-599.8)*np.where(l<599.8,.0264,.0323);t3=(l-501.1)*np.where(l<501.1,.0490,.0382);return .362*np.exp(-.5*t1*t1)+1.056*np.exp(-.5*t2*t2)-.065*np.exp(-.5*t3*t3)
def ybar(l):
 t1=(l-568.8)*np.where(l<568.8,.0213,.0247);t2=(l-530.9)*np.where(l<530.9,.0613,.0322);return .821*np.exp(-.5*t1*t1)+.286*np.exp(-.5*t2*t2)
def zbar(l):
 t1=(l-437.0)*np.where(l<437.0,.0845,.0278);t2=(l-459.0)*np.where(l<459.0,.0385,.0725);return 1.217*np.exp(-.5*t1*t1)+.681*np.exp(-.5*t2*t2)
cmf=np.column_stack((xbar(w),ybar(w),zbar(w)))
def xyz(a):return np.trapezoid(a[:,None]*cmf,w,axis=0)
def chrom(v):return v[:2]/v.sum()
def uv(v):
 den=v[0]+15*v[1]+3*v[2];return np.array([4*v[0]/den,9*v[1]/den])
# Relative radiator powers, intentionally hypothetical; both have Y=1.
cool=.5*g(450,18)+.5*g(580,70);warm=.1*g(450,18)+.9*g(580,70);cool/=xyz(cool)[1];warm/=xyz(warm)[1]
a,b=xyz(cool),xyz(warm);mid=(cool+warm)/2; assert np.allclose(xyz(2*mid),a+b,atol=1e-13)
print('cold_xy %.9f %.9f warm_xy %.9f %.9f' % (*chrom(a),*chrom(b)))
print('h_m receiver_x_m true_x true_y homogeneous_x homogeneous_y delta_uv_relative_illuminance_error_pct')
for h in (.2,.5,1.,2.,10.,100.):
 for x in (0.,.4):
  weights=h*h/(h*h+(x-np.array([-.4,.4]))**2)**2
  real=weights[0]*a+weights[1]*b;approx=weights.sum()*(a+b)/2
  d=np.linalg.norm(uv(real)-uv(approx));rel=100*(approx[1]/real[1]-1)
  print('%.1f %.1f %.9f %.9f %.9f %.9f %.9f %+.9f' % (h,x,*chrom(real),*chrom(approx),d,rel))
  assert abs(rel)<1e-10
  if x==0:assert d<1e-14
  if h==100 and x==.4:assert d<1e-5
print('array_spectral_sum_max_abs',np.max(np.abs(cool+warm-2*mid)))
print('equal_die_Y',a[1],b[1],'; assert passed')
