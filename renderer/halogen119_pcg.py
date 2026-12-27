"""Forward Fresnel ray tracing with per-ray GPU PCG rather than a random table."""
import numpy as np
import office_realistic
import mitsuba as mi
import drjit as dr
from halogen119_geometry import GLASS_IOR as IOR


def trace_chunk(scene,mirror,capsule,pos,direction,random_seed=11901,max_events=64):
    n=len(pos);p=mi.Point3f(pos[:,0],pos[:,1],pos[:,2]);d=mi.Vector3f(direction[:,0],direction[:,1],direction[:,2])
    active=dr.full(mi.Bool,True,n);exited=dr.full(mi.Bool,False,n);md=dr.zeros(mi.UInt32,n);gd=dr.zeros(mi.UInt32,n);step=dr.zeros(mi.UInt32,n);out=dr.zeros(mi.Vector3f,n)
    # Distinct stream per lane: scalar initseq would correlate all photons.
    lane=dr.arange(mi.UInt32,n)
    rng=mi.PCG32(size=n,initstate=mi.UInt64(random_seed),initseq=mi.UInt64(lane)+mi.UInt64(random_seed+0x9e3779b9));has_glass=capsule is not None
    def cond(p,d,active,exited,md,gd,step,out,rng):return active&(step<max_events)
    def body(p,d,active,exited,md,gd,step,out,rng):
        si=scene.ray_intersect(mi.Ray3f(p,d),active);te=dr.select(d.z<0,-p.z/d.z,dr.inf)
        escape=active&(d.z<0)&(te>=0)&(te<si.t);out=dr.select(escape,d,out);exited|=escape
        mirror_hit=active&~escape&si.is_valid()&(si.shape==mirror)
        glass_hit=active&~escape&si.is_valid()&(si.shape==capsule) if has_glass else dr.full(mi.Bool,False,n)
        reflected=d-2*dr.dot(d,si.n)*si.n
        if has_glass:
            entering=dr.dot(d,si.n)<0.;nf=dr.select(entering,si.n,-si.n);ci=dr.clip(-dr.dot(d,nf),0.,1.)
            eta=dr.select(entering,1./IOR,IOR);sin2=eta*eta*(1-ci*ci);tir=sin2>=1.;ct=dr.sqrt(dr.maximum(1-sin2,0.))
            rs=(eta*ci-ct)/dr.maximum(eta*ci+ct,1e-15);rp=(ci-eta*ct)/dr.maximum(ci+eta*ct,1e-15)
            fresnel=dr.select(tir,1.,.5*(rs*rs+rp*rp));u=rng.next_float32(glass_hit)
            reflect=mirror_hit|(glass_hit&(u<fresnel));transmit=glass_hit&~reflect
            refracted=eta*d+(eta*ci-ct)*nf
            nd=dr.select(reflect,reflected,dr.select(transmit,refracted,d))
        else:nd=reflected
        live=mirror_hit|glass_hit;p=dr.select(live,si.p+1e-8*nd,p);d=dr.select(live,nd,d)
        md=dr.select(mirror_hit,md+1,md);gd=dr.select(glass_hit,gd+1,gd)
        return p,d,live,exited,md,gd,step+1,out,rng
    p,d,active,exited,md,gd,step,out,rng=dr.while_loop((p,d,active,exited,md,gd,step,out,rng),cond,body,mode='symbolic',max_iterations=max_events)
    dr.eval(exited,active,md,gd,out);mask=np.asarray(exited)
    dirs=np.stack((np.asarray(out.x)[mask],np.asarray(out.y)[mask],np.asarray(out.z)[mask]),axis=1)
    return dirs,np.asarray(md)[mask],np.asarray(gd)[mask],int(np.count_nonzero(np.asarray(active)))
