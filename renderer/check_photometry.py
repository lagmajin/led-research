import numpy as np
import photometry

def shape(v):
    return v[:,2]*(1+.3*v[:,0])

scale, integral = photometry.area_scale(shape)
nodes, w0 = np.polynomial.legendre.leggauss(256); cap=np.cos(np.radians(85))
mu=np.concatenate([(nodes+1)*cap/2,cap+(nodes+1)*(1-cap)/2]);w=np.concatenate([w0*cap/2,w0*(1-cap)/2])
phi=(np.arange(720)+.5)*2*np.pi/720
m,p=np.meshgrid(mu,phi,indexing="ij"); r=np.sqrt(1-m*m)
v=np.stack([r*np.cos(p),r*np.sin(p),m],axis=-1).reshape(-1,3)
flux=np.sum(photometry.area_strength(shape,v,scale).reshape(m.shape)*w[:,None])*2*np.pi/len(phi)
assert abs(flux-4*np.pi)<1e-5
theta=np.radians(np.array([0,30,60,80])); rays=np.stack([np.sin(theta),np.zeros(4),np.cos(theta)],axis=1)
assert np.allclose(photometry.area_strength(shape,rays,scale),scale*shape(rays))
print(f"synthetic_profile_integral={integral:.9f} scale={scale:.9f} flux={flux:.9f} target={4*np.pi:.9f}")
print("assert: passed")
