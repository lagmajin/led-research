"""Hybrid interface RNG for the hypothetical 119 forward tracer.

Each ray indexes a NumPy float32 table by *glass hit count* for its first
16 glass hits. Later glass hits draw from a per-lane PCG stream; masked lanes
do not advance. Mirror hits do not consume table entries. In contrast the
reference table is indexed by total event count, so even the early numbers
are generally different and bitwise-identical paths must not be expected.

The Fresnel estimator is unchanged in expectation only under the assumption
that each adaptive branch receives an independent, conditionally uniform
draw. Both generators are pseudorandom, use deterministically derived seeds,
and their cross-stream and geometry correlations are not proven absent.
Finite-precision uniforms and branch cutoffs can also differ. Compare across
seeds and against the full-table reference before using this experimentally.

At N=100000 and max_events=128, the random table shrinks from 51.2 MB to
6.4 MB (87.5% less table data); a PCG state can require two 64-bit words per
lane (1.6 MB). These are nominal payload sizes, not measured VRAM or speed.
"""
import numpy as np
import office_realistic
import mitsuba as mi
import drjit as dr
import halogen119_trace as reference
from halogen119_geometry import GLASS_IOR as IOR


def trace_chunk(scene, mirror, capsule, pos, direction, random_seed=11901,
                max_events=64, return_stats=False):
    n=len(pos)
    if n<1 or len(direction)!=n or max_events<1:
        raise ValueError('nonempty matching ray arrays and positive event limit required')
    if capsule is None:
        result=reference.trace_chunk(scene,mirror,None,pos,direction,random_seed,max_events)
        return (*result,{'fallback_rays':0,'fallback_events':0,'table_rows':0}) if return_stats else result
    rows=min(16,int(max_events))
    if rows*n>2**32-1:
        raise ValueError('random table index exceeds UInt32')
    table=mi.Float(np.random.default_rng(random_seed).random((rows,n),dtype=np.float32).ravel())
    lane=dr.arange(mi.UInt32,n)
    # Distinct stream per lane and separate seed domain from NumPy's seed.
    pcg_seed=(int(random_seed)^0xD1B54A32D192ED03)&0xffffffffffffffff
    rng=mi.PCG32(size=n,initstate=mi.UInt64(pcg_seed),initseq=mi.UInt64(lane)+mi.UInt64(0x9e3779b9))
    p=mi.Point3f(pos[:,0],pos[:,1],pos[:,2]);d=mi.Vector3f(direction[:,0],direction[:,1],direction[:,2])
    active=dr.full(mi.Bool,True,n);exited=dr.full(mi.Bool,False,n)
    md=dr.zeros(mi.UInt32,n);gd=dr.zeros(mi.UInt32,n);step=dr.zeros(mi.UInt32,n)
    fallback_count=dr.zeros(mi.UInt32,n);out=dr.zeros(mi.Vector3f,n)
    def cond(p,d,active,exited,md,gd,step,fallback_count,out,rng):
        return active&(step<max_events)
    def body(p,d,active,exited,md,gd,step,fallback_count,out,rng):
        si=scene.ray_intersect(mi.Ray3f(p,d),active)
        te=dr.select(d.z<0,-p.z/d.z,dr.inf)
        escape=active&(d.z<0)&(te>=0)&(te<si.t)
        out=dr.select(escape,d,out);exited|=escape
        mirror_hit=active&~escape&si.is_valid()&(si.shape==mirror)
        glass_hit=active&~escape&si.is_valid()&(si.shape==capsule)
        reflected=d-2*dr.dot(d,si.n)*si.n
        entering=dr.dot(d,si.n)<0.;nf=dr.select(entering,si.n,-si.n)
        ci=dr.clip(-dr.dot(d,nf),0.,1.);eta=dr.select(entering,1./IOR,IOR)
        sin2=eta*eta*(1-ci*ci);tir=sin2>=1.;ct=dr.sqrt(dr.maximum(1-sin2,0.))
        rs=(eta*ci-ct)/dr.maximum(eta*ci+ct,1e-15)
        rp=(ci-eta*ct)/dr.maximum(ci+eta*ct,1e-15)
        fresnel=dr.select(tir,1.,.5*(rs*rs+rp*rp))
        table_hit=glass_hit&(gd<rows);fallback_hit=glass_hit&~table_hit
        table_index=dr.minimum(gd,rows-1)*n+lane
        table_u=dr.gather(mi.Float,table,table_index,table_hit)
        pcg_u=rng.next_float32(fallback_hit)
        u=dr.select(table_hit,table_u,pcg_u)
        reflect=mirror_hit|(glass_hit&(u<fresnel));transmit=glass_hit&~reflect
        refracted=eta*d+(eta*ci-ct)*nf
        nd=dr.select(reflect,reflected,dr.select(transmit,refracted,d))
        live=mirror_hit|glass_hit;p=dr.select(live,si.p+1e-8*nd,p);d=dr.select(live,nd,d)
        md=dr.select(mirror_hit,md+1,md);gd=dr.select(glass_hit,gd+1,gd)
        if return_stats:
            fallback_count=dr.select(fallback_hit,fallback_count+1,fallback_count)
        return p,d,live,exited,md,gd,step+1,fallback_count,out,rng
    p,d,active,exited,md,gd,step,fallback_count,out,rng=dr.while_loop(
        (p,d,active,exited,md,gd,step,fallback_count,out,rng),cond,body,
        mode='symbolic',max_iterations=max_events)
    if return_stats:
        dr.eval(exited,active,md,gd,fallback_count,out)
    else:
        dr.eval(exited,active,md,gd,out)
    mask=np.asarray(exited)
    dirs=np.stack((np.asarray(out.x)[mask],np.asarray(out.y)[mask],np.asarray(out.z)[mask]),axis=1)
    result=(dirs,np.asarray(md)[mask],np.asarray(gd)[mask],int(np.count_nonzero(np.asarray(active))))
    if return_stats:
        counts=np.asarray(fallback_count)
        return (*result,{'fallback_rays':int(np.count_nonzero(counts)),
                         'fallback_events':int(np.sum(counts,dtype=np.uint64)),
                         'table_rows':rows})
    return result
