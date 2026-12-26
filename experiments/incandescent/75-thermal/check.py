"""Planck emission of an oscillating ideal blackbody and equal-mean-T approximation."""
from pathlib import Path
import numpy as np
h=6.62607015e-34;c=299792458.;k=1.380649e-23
root=Path(__file__).resolve().parents[3]
tab=np.loadtxt(root/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
wl=np.arange(380.,781.);cmf=np.stack([np.interp(wl,tab[:,0],tab[:,i]) for i in (1,2,3)],axis=1)
def planck(t):
 lam=wl*1e-9; return (2*h*c*c)/(lam**5*np.expm1(h*c/(lam*k*np.asarray(t)[...,None]))) * 1e-9
reference=planck(3000); ref_xyz=np.trapezoid(reference[:,None]*cmf,wl,axis=0);ref_xy=ref_xyz[:2]/ref_xyz.sum()
print('amplitude_K mean_temperature_K relative_Y_percent delta_xy gray450_error_percent gray650_error_percent bolometric_relative_percent')
for amp in (0,100,300,600):
 t=3000+amp*np.sin(np.arange(4096)*2*np.pi/4096);avg=planck(t).mean(axis=0);xyz=np.trapezoid(avg[:,None]*cmf,wl,axis=0);xy=xyz[:2]/xyz.sum();factor=xyz[1]/ref_xyz[1]
 e=(reference*factor/avg-1)*100; bol=(np.mean(t**4)/3000**4-1)*100
 print(f'{amp} {t.mean():.9f} {(factor-1)*100:.9f} {np.linalg.norm(xy-ref_xy):.9f} {e[70]:+.9f} {e[270]:+.9f} {bol:.9f}')
 assert np.all(avg>=reference*(1-1e-12)); assert abs(t.mean()-3000)<1e-10
 if amp==0: assert np.max(np.abs(e))<1e-9
 if amp>0: assert xyz[1]>ref_xyz[1]
# Periodic trapezoid refinement in the strongest case.
a=planck(3000+600*np.sin(np.arange(4096)*2*np.pi/4096)).mean(axis=0)
b=planck(3000+600*np.sin(np.arange(8192)*2*np.pi/8192)).mean(axis=0)
print('time_refinement_max_relative',f'{np.max(np.abs(a/b-1)):.12g}')
assert np.max(np.abs(a/b-1))<1e-12
print('assert: passed')
