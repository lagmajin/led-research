"""Check a conservative enclosing sphere for finite-cylinder ray candidates."""
import numpy as np

rng=np.random.default_rng(116); n=100000; length=.0025; radius=.00025
orig=rng.uniform([-.01,-.01,-.01],[.01,.01,.01],(n,3))
target=rng.uniform([-.0002,-.0002,-.001],[.0002,.0002,.001],(n,3))
direction=target-orig;direction/=np.linalg.norm(direction,axis=1)[:,None]
limit=rng.uniform(.002,.03,n)
a=np.sum(direction[:,:2]**2,axis=1);b=2*np.sum(orig[:,:2]*direction[:,:2],axis=1);c=np.sum(orig[:,:2]**2,axis=1)-radius**2
disc=b*b-4*a*c;root=np.sqrt(np.maximum(disc,0));safe=np.maximum(2*a,1e-300)
t0=(-b-root)/safe;t1=(-b+root)/safe
def valid(t):
    z=orig[:,2]+t*direction[:,2]
    return (disc>=0)&(a>1e-14)&(t>1e-9)&(t<=limit)&(np.abs(z)<=length/2)
hit=valid(t0)|valid(t1)
closest=np.clip(-np.sum(orig*direction,axis=1),0,limit)
distance2=np.sum((orig+closest[:,None]*direction)**2,axis=1)
sphere=distance2<=(length/2+radius+1e-10)**2
miss=np.count_nonzero(hit&~sphere)
print('rays',n,'cylinder_hits',hit.sum(),'sphere_candidates',sphere.sum(),'misses',miss)
print('tight_radius',np.hypot(length/2,radius),'used_radius',length/2+radius+1e-10)
assert hit.sum()>1000 and miss==0
assert length/2+radius+1e-10>np.hypot(length/2,radius)
# A tangent to the cylinder side remains inside the deliberately larger sphere.
tangent=np.array([radius,0.,0.]);assert tangent@tangent<(length/2+radius)**2
