"""Lossless Fresnel water interface and Schlick approximation: NumPy only."""
import numpy as np
n1=1.;n2=1.333
F0=((n1-n2)/(n1+n2))**2
print('angle_deg fresnel schlick abs_error')
for deg in (0,30,45,60,75,85):
 c=np.cos(np.deg2rad(deg));t=np.sqrt(1-(n1/n2)**2*(1-c*c));rs=((n1*c-n2*t)/(n1*c+n2*t))**2;rp=((n1*t-n2*c)/(n1*t+n2*c))**2;F=(rs+rp)/2;S=F0+(1-F0)*(1-c)**5;print(f'{deg:3d} {F:.9f} {S:.9f} {abs(F-S):.9f}')
assert np.isclose(F0,0.020373187841971414)
# Single planar mirror: reflected angle equals incidence angle.
incident=np.array([.6,0,-.8]);normal=np.array([0.,0.,1.]);reflected=incident-2*np.dot(incident,normal)*normal
print('mirror_incident',*incident,'reflected',*reflected);assert np.allclose(reflected,[.6,0,.8])
