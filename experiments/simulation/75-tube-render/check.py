"""Ideal open-cylinder photometry: analytical far field and near-field quadrature."""
import numpy as np
R=.016;L=1.2;rad=1.; N=2048
phi=(np.arange(N)+.5)*(2*np.pi/N);cp=np.cos(phi); y=((np.arange(N)+.5)/N-.5)*L
print('d_over_R exact_lx point_lx point_relative_error_pct')
for mult in (2,5,10,50,200):
 d=mult*R;xx=d-R*cp[:,None];rr2=xx*xx+y[None,:]**2+(R*np.sin(phi[:,None]))**2
 value=rad*np.sum(np.maximum(d*cp[:,None]-R,0)*xx/(rr2*rr2))*R*(2*np.pi/N)*(L/N)
 far=rad*2*R*L/d**2
 print(f'{mult} {value:.9f} {far:.9f} {100*(far/value-1):+.9f}')
 if mult==2: assert far/value>1.1
 if mult==200: assert abs(far/value-1)<.03
print('analytic_projected_area',2*R*L,'area',2*np.pi*R*L)
# Mean projected area of cylinder over unit sphere is A/4, with open caps.
theta=(np.arange(N)+.5)*np.pi/N;solid_angle_mean=np.sum(2*R*L*np.sin(theta)*2*np.pi*np.sin(theta))*(np.pi/N)/(4*np.pi);print('mean_projected_area',f'{solid_angle_mean:.12f}','area_over_4',f'{2*np.pi*R*L/4:.12f}');assert abs(solid_angle_mean-2*np.pi*R*L/4)<1e-11
