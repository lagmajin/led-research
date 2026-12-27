"""Verify input photometry, chart extraction, and truncation; not an independent fit."""
import numpy as np
from PIL import Image
import halogen114 as h

theta,I,wavelengths,spd=h.measured_inputs()
th=np.linspace(0,90,9001); val=np.interp(th,theta,I)*.138
integrand=2*np.pi*val*np.sin(np.deg2rad(th))
total=np.trapezoid(integrand,np.deg2rad(th))
atten=np.clip(76-th,0,1)
used=np.trapezoid(integrand*atten,np.deg2rad(th))
print('peak_cd',I[0]*.138,'flux_0_90_lm',total,'flux_cutoff_76_lm',used,'loss_percent',(1-used/total)*100)
assert .9<used/total<=1
for n in (1024,1025,2049):
    q=(np.arange(n)+.5)*2/n-1; x,y=np.meshgrid(q,q)
    t=np.rad2deg(np.arctan(np.hypot(x,y)*np.tan(np.deg2rad(76))))
    tex=np.interp(t,theta,I)/I[0]; errors=[]
    for degrees in (0,5,15,30,45,60,75):
        u=(.5+.5*np.tan(np.deg2rad(degrees))/np.tan(np.deg2rad(76)))*n-.5; v=n/2-.5
        i=int(u); j=int(v); f=u-i; g=v-j
        actual=(1-g)*((1-f)*tex[j,i]+f*tex[j,i+1])+g*((1-f)*tex[j+1,i]+f*tex[j+1,i+1])
        errors.append(actual-np.interp(degrees,theta,I)/I[0])
    print('texture',n,'bytes',n*n*4,'axis_error',errors[0],'seven_directions_max_abs_error',max(map(abs,errors)))
    if n==2049: assert max(map(abs,errors))<.001
path=h.fetch('gamma-spectrum.png','https://www.olino.org/wp-content/uploads/2009/02/gamma_35w_gu10_halogen_powerspectrum.png','d7f3784212870fef6b3f05387822a205a9a3ae6df0f0a5e183f350082c2df96a')
im=np.asarray(Image.open(path).convert('RGB')); wave=np.arange(390.,771.,10.); val=[]
for nm in wave:
    x=int(round(81+(nm-380)*694/400)); points=np.where(np.all(im[38:383,x-2:x+3]<35,axis=2))[0]+38
    assert len(points)>0
    val.append((382-float(np.median(points)))*.024/344)
val=np.asarray(val)
cmf=np.loadtxt(h.ROOT.parent/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
grid=np.arange(390.,771.); v=np.interp(grid,wave,val)
xyz=np.array([np.trapezoid(v*np.interp(grid,cmf[:,0],cmf[:,i]),grid) for i in (1,2,3)])
xy=xyz[:2]/xyz.sum(); lux=683*xyz[1]
print('chart_390_770_xy',*xy,'reported_xy',.4672,.4125,'difference',*(xy-np.array([.4672,.4125])))
print('chart_nominal_lux',lux,'reported_on_axis_cd_at_1m',307,'ratio',lux/307)
assert np.all(np.abs(xy-np.array([.4672,.4125]))<.01)
