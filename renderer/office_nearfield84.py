"""AcuVivid far-field IES, two assumed spatial distributions, near-field test."""
import numpy as np
import office_measured83_source as source
p,flux,w,s,f=source.calibration();n=512;q=(np.arange(n)+.5)/n-.5;x,y=np.meshgrid(q*.0127,q*.29845);dist_amp=1+.8*np.cos(2*np.pi*y/.29845);assert np.isclose(dist_amp.mean(),1)
for h in (.05,.1,.2,.5,1.,2.):
 r=np.sqrt(x*x+y*y+h*h);v=np.stack([-x/r,-y/r,h/r],axis=-1);I=p.shape(v.reshape(-1,3)).reshape(n,n)*p.maximum
 uniform=np.mean(I*h/r**3);nonuniform=np.mean(dist_amp*I*h/r**3);point=float(p.values[0,0]/h**2)
 print(f'h_m {h:.3f} uniform_lx {uniform:.6f} assumed_center_weighted_lx {nonuniform:.6f} point_lx {point:.6f} point_vs_uniform_pct {100*(point/uniform-1):.6f} weighted_vs_uniform_pct {100*(nonuniform/uniform-1):.6f}')
