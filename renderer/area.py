import numpy as np

# A downward-facing rectangular Lambert emitter; point reference intensity is 1.
def radiance(length,width):
    return 4.0/(length*width)

def sample(rng,n,center,length,width):
    p=np.broadcast_to(np.asarray(center,dtype=float),(n,3)).copy()
    p[:,0]+=(rng.random(n)-.5)*length
    p[:,1]+=(rng.random(n)-.5)*width
    return p

def intersection(p,d,center,length,width):
    t=np.full(len(p),np.inf)
    good=d[:,2]>1e-12
    t[good]=(center[2]-p[good,2])/d[good,2]
    good &= t>1e-5
    x=p[:,0]+np.where(good,t,0)*d[:,0]
    y=p[:,1]+np.where(good,t,0)*d[:,1]
    good &= (np.abs(x-center[0])<=length/2)&(np.abs(y-center[1])<=width/2)
    return np.where(good,t,np.inf)
