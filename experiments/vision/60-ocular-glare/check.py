import numpy as np

# NIST publication 917534: CIE General Disability Glare approximation.
# E: glare illuminance at the eye [lx] in plane perpendicular to sight;
# theta: angular separation [degrees], age [years], p: pigmentation parameter.
def glare_coefficient(theta, age, p):
    theta=np.asarray(theta,dtype=float)
    assert np.all((theta>0.1)&(theta<100))
    return 10/theta**3+(5/theta**2+0.1*p/theta)*(1+(age/62.5)**4)+0.0025*p

def disk_factor(center,radius,age,p,nr=120,nphi=360,spherical=False):
    # Equal-area planar angular-disk quadrature, uniform illuminance contribution.
    r=radius*np.sqrt((np.arange(nr)+.5)/nr)
    phi=2*np.pi*(np.arange(nphi)+.5)/nphi
    if spherical:
        # Equal solid-angle cone: cos(alpha) uniformly distributed.
        a=np.arccos(1-(1-np.cos(np.deg2rad(radius)))*(np.arange(nr)+.5)/nr)
        t=np.deg2rad(center)
        theta=np.rad2deg(np.arccos(np.clip(np.cos(t)*np.cos(a[:,None])+np.sin(t)*np.sin(a[:,None])*np.cos(phi),-1,1)))
    else:
        theta=np.sqrt(center**2+r[:,None]**2+2*center*r[:,None]*np.cos(phi))
    return float(glare_coefficient(theta,age,p).mean())

print('CENTER_DEG RADIUS_DEG AGE P E_LUX POINT_CD_M2 DISK_CD_M2 POINT_ERROR_PERCENT PLANAR_VS_SPHERE_PERCENT')
for center in [2.,5.,10.]:
 for radius in [.25,1.]:
  for age in [25.,65.]:
   E=1.;p=.5;point=E*float(glare_coefficient(center,age,p));disk=E*disk_factor(center,radius,age,p)
   sphere=E*disk_factor(center,radius,age,p,spherical=True)
   print(f'{center:5.2f} {radius:5.2f} {age:3.0f} {p:.2f} {E:.1f} {point:.8f} {disk:.8f} {100*(point/disk-1):+.4f} {100*(disk/sphere-1):+.6f}')
   assert abs(disk/sphere-1)<.001
   assert disk>0 and point>0
   fine=disk_factor(center,radius,age,p,nr=240,nphi=720)
   assert abs(fine-disk)/fine<1e-5
# Fixed total source illuminance means shrinking angular radius converges to point source.
assert abs(disk_factor(5,.01,25,.5)/glare_coefficient(5,25,.5)-1)<1e-5
assert disk_factor(2,1,65,.5)>glare_coefficient(2,65,.5)
assert abs(glare_coefficient(5,62.5,0)-(10/5**3+2*5/5**2)) < 1e-14
try:
    glare_coefficient(.1,25,.5)
except AssertionError:
    pass
else:
    raise AssertionError('CIE validity range must reject theta <= 0.1 degrees')
print('assert: passed')
