"""Check perspective texture coordinates against an analytic angular profile."""
import numpy as np

n=1024
cutoff=np.deg2rad(76.)
q=(np.arange(n)+.5)*2/n-1
x,y=np.meshgrid(q,q)
t=np.arctan(np.hypot(x,y)*np.tan(cutoff))
texture=np.exp(-4*np.sin(t)**2)
angles=np.deg2rad([0.,5.,15.,30.,45.,60.,75.])
u=(.5+.5*np.tan(angles)/np.tan(cutoff))*n-.5
v=np.full_like(u,n/2-.5)
i=np.floor(u).astype(int); j=np.floor(v).astype(int); fu=u-i; fv=v-j
sample=(1-fv)*((1-fu)*texture[j,i]+fu*texture[j,i+1])+fv*((1-fu)*texture[j+1,i]+fu*texture[j+1,i+1])
truth=np.exp(-4*np.sin(angles)**2)
print('theta_deg exact texture absolute_error')
for angle,a,b in zip(np.rad2deg(angles),truth,sample): print(f'{angle:.0f} {a:.9f} {b:.9f} {abs(a-b):.9f}')
print('maximum_absolute_error',np.max(np.abs(sample-truth)))
assert np.max(np.abs(sample-truth))<.001
assert np.all(np.diff(truth)<0)
