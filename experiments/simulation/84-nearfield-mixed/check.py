"""Idealized far-field-equivalent line sources and photometric patch check."""
import numpy as np
N=200000;x=((np.arange(N)+.5)/N-.5)*.29845;w=1+.8*np.cos(2*np.pi*x/.29845);assert abs(w.mean()-1)<1e-14
print('distance_m uniform_norm weighted_norm relative_difference_percent')
for h in (.05,.1,.2,.5,1.,2.):
 f=h/(h*h+x*x)**1.5;u=f.mean();v=(f*w).mean();print(f'{h:.2f} {u:.9f} {v:.9f} {100*(v/u-1):.9f}')
assert ((f*w).mean()/f.mean()-1)<.01
E=631.;rho=.76;L=149.;prediction=E*rho/np.pi;print(f'input_E_lx {E:.1f} rho {rho:.2f} predicted_L_cd_m2 {prediction:.9f} published_L_cd_m2 {L:.1f} relative_difference_percent {100*(prediction/L-1):.9f}')
assert np.isclose(prediction,152.6486890183)
