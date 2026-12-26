import numpy as np
import area

rng=np.random.default_rng(61);length=1.2;width=.15;center=np.array([0.,0.,3.99]);a=area.radiance(length,width)
flux=np.pi*length*width*a
assert np.isclose(flux,4*np.pi)
origins=np.array([[0.,0.,0.],[2.,0.,0.],[0.,0.,4.1]])
directions=np.array([[0.,0.,1.],[0.,0.,1.],[0.,0.,-1.]])
distances=area.intersection(origins,directions,center,length,width)
assert np.isfinite(distances[0]) and np.isinf(distances[1:]).all()
# Direct illuminance at (0,0,0) by independent quadrature and MC area samples.
x=np.linspace(-length/2,length/2,801);y=np.linspace(-width/2,width/2,201);xx,yy=np.meshgrid(x,y);h=center[2]
f=4*h*h/(xx*xx+yy*yy+h*h)**2
reference=np.trapezoid(np.trapezoid(f,x,axis=1),y)/ (length*width)
q=area.sample(rng,200000,center,length,width);r2=np.sum(q*q,axis=1);values=4*h*h/r2**2;mc=values.mean();stderr=values.std(ddof=1)/np.sqrt(values.size)
assert abs(mc-reference)<5*stderr
# Sphere partially covers a finite source at an off-axis floor point.
p=np.broadcast_to([1.,0.,0.],q.shape);d=q-p;dist=np.linalg.norm(d,axis=1);d/=dist[:,None];oc=p-np.array([0.,0.,1.15]);b=np.sum(oc*d,axis=1);disc=b*b-np.sum(oc*oc,axis=1)+.65**2;t=-b-np.sqrt(np.maximum(disc,0));visibility=np.mean(~((disc>=0)&(t>1e-5)&(t<dist)))
assert .4<visibility<.8
print(f'flux_lambert={flux:.9f} flux_isotropic={4*np.pi:.9f}')
print(f'area_illuminance_quad={reference:.9f} mc={mc:.9f} stderr={stderr:.9f}')
print(f'partial_shadow_visibility={visibility:.6f} samples={len(q)}')
print('assert: passed')
