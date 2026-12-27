"""Bounded symbolic GPU loop equivalent to halogen117_trace.trace_chunk."""
import numpy as np
import office_realistic
import mitsuba as mi
import drjit as dr


def trace_chunk(scene,mirror,pos,direction):
    p=mi.Point3f(pos[:,0],pos[:,1],pos[:,2]);d=mi.Vector3f(direction[:,0],direction[:,1],direction[:,2]);n=len(pos)
    active=dr.full(mi.Bool,True,n);exited=dr.full(mi.Bool,False,n)
    depth=dr.zeros(mi.UInt32,n);step=dr.zeros(mi.UInt32,n);out=dr.zeros(mi.Vector3f,n)
    def cond(p,d,active,exited,depth,step,out):
        return active&(step<32)
    def body(p,d,active,exited,depth,step,out):
        si=scene.ray_intersect(mi.Ray3f(p,d),active)
        te=dr.select(d.z<0,-p.z/d.z,dr.inf)
        escape=active&(d.z<0)&(te>=0)&(te<si.t)
        out=dr.select(escape,d,out);exited|=escape
        reflective=active&~escape&si.is_valid()&(si.shape==mirror)
        nd=d-2*dr.dot(d,si.n)*si.n
        p=dr.select(reflective,si.p+1e-8*nd,p);d=dr.select(reflective,nd,d)
        depth=dr.select(reflective,depth+1,depth)
        return p,d,reflective,exited,depth,step+1,out
    p,d,active,exited,depth,step,out=dr.while_loop((p,d,active,exited,depth,step,out),cond,body,mode='symbolic',max_iterations=32)
    dr.eval(exited,active,depth,out)
    mask=np.asarray(exited);remaining=int(np.count_nonzero(np.asarray(active)))
    dirs=np.stack((np.asarray(out.x)[mask],np.asarray(out.y)[mask],np.asarray(out.z)[mask]),axis=1)
    return dirs,np.asarray(depth)[mask],remaining
