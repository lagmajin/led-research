"""Published 24-point panel lux versus idealized quadrature; NumPy only.
Mokran et al., 2026, Tables 5-7, CC BY 4.0, doi:10.1080/15502724.2025.2577328.
"""
import numpy as np
heights=np.array([1,1.5,2,3,4,5,6,7.]);offsets=np.array([0.,.5,1.]);truth=np.array([[1447.2,646.4,384,177,101,65,45,33],[1041.7,538.7,343.3,166.8,97.1,67.5,47,34],[451.3,360.4,262.1,146.2,92.3,63.7,44,33]])
N=512;q=(np.arange(N)+.5)/N*.55-.275;x,y=np.meshgrid(q,q);I0=1689.4;area=.55**2;L=I0/area;v=[];p=[]
for off in offsets:
 for h in heights:
  r2=(x-off)**2+y*y+h*h;v.append(L*area*np.mean(h*h/(r2*r2)));p.append(I0*h*h/(h*h+off*off)**2)
v=np.array(v).reshape(3,8);p=np.array(p).reshape(3,8)
for name,a in [('area_nadir',v),('point_nadir',p),('area_flux',v*(4925/np.pi/I0))]:
 d=a-truth;print(f'{name} rmse_lx {np.sqrt(np.mean(d*d)):.9f} mae_lx {np.mean(abs(d)):.9f} mape_percent {100*np.mean(abs(d)/truth):.9f} bias_lx {d.mean():.9f}')
print(f'axis_1m measured_lx {truth[0,0]:.3f} area_lx {v[0,0]:.9f} point_lx {p[0,0]:.9f}');print(f'flux_lambert_I0_cd {4925/np.pi:.9f} assumed_nadir_I0_cd {I0:.3f}')
assert np.mean((v-truth)**2)<np.mean((p-truth)**2)
