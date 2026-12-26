"""Compare normalized continuous reconstruction filters at the pixel Nyquist rate."""
import numpy as np
x=np.linspace(-2.4,2.4,240001);dx=x[1]-x[0];sigma=.6
# Mitsuba-style Gaussian subtracts its value at the 4-sigma boundary.
g=np.maximum(np.exp(-.5*(x/sigma)**2)-np.exp(-8),0);g/=np.trapezoid(g,x)
# Exact unit-width normalized box response at frequency f cycles/pixel.
print('frequency_cyc_per_pixel box_gain gaussian_gain gaussian_vs_box_percent')
for f in (0.,.125,.25,.5,1.):
 box=np.sinc(f);gauss=np.trapezoid(g*np.cos(2*np.pi*f*x),x);pct=100*gauss/box if abs(box)>1e-12 else float('nan');print(f'{f:.3f} {box:.9f} {gauss:.9f} {pct:.9f}')
 if f==0:assert abs(gauss-1)<1e-12
 if f==.5:assert gauss<box
print('gaussian_sigma_pixels',sigma,'gaussian_radius_pixels',4*sigma,'box_radius_pixels',.5)

# glTF Y-up to office Z-up: proper +90° rotation about X, no mirror.
rot=np.array([[1.,0,0],[0,0,-1],[0,1,0]]); front=rot@np.array([0.,0,1.]);print('monitor_rotation_determinant',f'{np.linalg.det(rot):.9f}','forward',*front);assert np.allclose(rot.T@rot,np.eye(3)) and abs(np.linalg.det(rot)-1)<1e-12 and np.allclose(front,[0,-1,0])
