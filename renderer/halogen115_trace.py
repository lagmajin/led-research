"""Forward tracing of an assumed GU10 helical filament inside a conical mirror.

This analytic cone has the same dimensions as halogen114's inner mesh. Rays
sample the 20 cylinder sides and Lambert emission; they reflect specularly.
Cylinder re-intersections and the rear opening absorb rays.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import halogen114

ROOT=Path(__file__).resolve().parent
R0=.006; R1=.021; H=.039; K=(R1-R0)/H
R_FIL=.00025


def filament():
    # Local z points downward, from the cone's small end to its open end.
    t=np.arange(21)*2*np.pi/5
    return np.stack((.002*np.cos(t),.002*np.sin(t),H-(.022+np.arange(21)*.00055)),axis=1)


def simulate(count,seed,block_filament=True,cull=False,stats=None):
    rng=np.random.default_rng(seed); pts=filament(); delta=np.diff(pts,axis=0)
    lengths=np.linalg.norm(delta,axis=1); ax=delta/lengths[:,None]
    ids=rng.choice(len(lengths),size=count,p=lengths/lengths.sum()); axis=ax[ids]
    basis=np.cross(axis,np.array([0.,0.,1.])); basis/=np.linalg.norm(basis,axis=1)[:,None]
    other=np.cross(axis,basis); phi=rng.uniform(0,2*np.pi,count)
    normal=basis*np.cos(phi)[:,None]+other*np.sin(phi)[:,None]
    pos=pts[ids]+rng.random(count)[:,None]*delta[ids]+R_FIL*normal
    tangent=np.cross(axis,normal); u=rng.random(count); az=rng.uniform(0,2*np.pi,count)
    direction=np.sqrt(1-u)[:,None]*normal+np.sqrt(u)[:,None]*(axis*np.cos(az)[:,None]+tangent*np.sin(az)[:,None])
    active=np.arange(count); pos=pos+1e-10*direction
    exited=[]; depths=[]; back=0; absorbed=0
    for bounce in range(32):
        if not len(active): break
        d=direction[active]; p=pos[active]; r=R0+K*p[:,2]
        A=d[:,0]**2+d[:,1]**2-(K*d[:,2])**2
        B=2*(p[:,0]*d[:,0]+p[:,1]*d[:,1]-r*K*d[:,2])
        C=p[:,0]**2+p[:,1]**2-r*r
        discriminant=np.maximum(B*B-4*A*C,0); sq=np.sqrt(discriminant)
        safeA=np.where(np.abs(A)>1e-14,2*A,1)
        t1=(-B-sq)/safeA; t2=(-B+sq)/safeA
        linear=np.divide(-C,B,out=np.full_like(B,np.inf),where=np.abs(B)>1e-14)
        t1=np.where(np.abs(A)>1e-14,t1,linear);t2=np.where(np.abs(A)>1e-14,t2,np.inf)
        t1=np.where(t1>1e-9,t1,np.inf);t2=np.where(t2>1e-9,t2,np.inf)
        tw=np.minimum(t1,t2)
        top=np.divide(H-p[:,2],d[:,2],out=np.full(len(active),np.inf),where=d[:,2]>1e-14)
        bottom=np.divide(-p[:,2],d[:,2],out=np.full(len(active),np.inf),where=d[:,2]<-1e-14)
        block=np.full(len(active),np.inf)
        if block_filament:
            for begin,unit,length in zip(pts[:-1],ax,lengths):
                if cull:
                    center=begin+unit*(length*.5); rel=p-center
                    limit=np.minimum(np.minimum(tw,top),np.minimum(bottom,block))
                    nearest=np.clip(-np.sum(rel*d,axis=1),0,limit)
                    closest=rel+nearest[:,None]*d
                    ix=np.flatnonzero(np.sum(closest*closest,axis=1)<=(length*.5+R_FIL+1e-10)**2)
                else:
                    ix=np.arange(len(active))
                if stats is not None:
                    stats[0]+=len(active);stats[1]+=len(ix)
                if not len(ix): continue
                subp=p[ix] if cull else p; subd=d[ix] if cull else d; op=subp-begin; av=op@unit; dv=subd@unit
                radial=op-av[:,None]*unit; transverse=subd-dv[:,None]*unit
                ca=np.sum(transverse*transverse,axis=1); cb=2*np.sum(radial*transverse,axis=1); cc=np.sum(radial*radial,axis=1)-R_FIL*R_FIL
                cd=cb*cb-4*ca*cc; good=(cd>=0)&(ca>1e-14); root=np.sqrt(np.maximum(cd,0))
                for candidate in ((-cb-root)/(2*np.maximum(ca,1e-14)),(-cb+root)/(2*np.maximum(ca,1e-14))):
                    along=av+candidate*dv
                    valid=good&(candidate>1e-9)&(along>=0)&(along<=length)
                    if cull: block[ix]=np.minimum(block[ix],np.where(valid,candidate,np.inf))
                    else: block=np.minimum(block,np.where(valid,candidate,np.inf))
        isexit=(top<tw)&(top<bottom)&(top<block); isback=(bottom<tw)&(bottom<top)&(bottom<block)
        isabsorbed=(block<top)&(block<bottom)&(block<tw)
        exited.append(d[isexit].copy());depths.append(np.full(isexit.sum(),bounce));back+=int(isback.sum())
        absorbed+=int(isabsorbed.sum()); wall=~(isexit|isback|isabsorbed); idx=active[wall]; dist=tw[wall]
        assert np.isfinite(dist).all(), 'unresolved ray intersection'
        hit=p[wall]+dist[:,None]*d[wall]; rr=R0+K*hit[:,2]
        n=np.stack((hit[:,0],hit[:,1],-K*rr),axis=1);n/=np.linalg.norm(n,axis=1)[:,None]
        reflected=d[wall]-2*np.sum(d[wall]*n,axis=1)[:,None]*n
        pos[idx]=hit+1e-10*reflected;direction[idx]=reflected;active=idx
    out=np.concatenate(exited); dep=np.concatenate(depths)
    assert len(out)+back+absorbed+len(active)==count
    return out,dep,back,absorbed,len(active),lengths.sum()


def main():
    p=argparse.ArgumentParser();p.add_argument('--rays',type=int,default=1000000);p.add_argument('--seeds',type=int,default=4);p.add_argument('--no-cull',action='store_true');p.add_argument('--output',type=Path,default=ROOT/'output115-trace');a=p.parse_args()
    if a.rays<1 or a.seeds<2: p.error('rays must be positive and seeds must be at least two')
    a.output.mkdir(parents=True,exist_ok=True)
    angles,table,_,_=halogen114.measured_inputs(); edges=np.linspace(0,90,37);omega=2*np.pi*(np.cos(np.deg2rad(edges[:-1]))-np.cos(np.deg2rad(edges[1:])))
    fine=np.linspace(0,90,90001);measured=np.interp(fine,angles,table)*.138;w=2*np.pi*measured*np.sin(np.deg2rad(fine));
    integral=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        mask=(fine>=lo)&(fine<=hi);integral.append(np.trapezoid(w[mask],np.deg2rad(fine[mask])))
    measured_bin=np.array(integral)/omega
    traces=[]; direct=[]; escaped=[]; backs=[]; blocks=[]; truncated=[]
    for i in range(a.seeds):
        rays,depth,back,blocked,remaining,length=simulate(a.rays,11501+i,cull=not a.no_cull)
        theta=np.rad2deg(np.arccos(np.clip(rays[:,2],-1,1)))
        hist=np.histogram(theta,bins=edges)[0]; h0=np.histogram(theta[depth==0],bins=edges)[0]
        traces.append(hist/len(rays)/omega);direct.append(h0/len(rays)/omega)
        escaped.append(len(rays)/a.rays);backs.append(back/a.rays);blocks.append(blocked/a.rays);truncated.append(remaining/a.rays)
        print('seed',11501+i,'escape',escaped[-1],'back',backs[-1],'filament_absorbed',blocks[-1],'truncated',truncated[-1],'direct',len(depth[depth==0])/a.rays,flush=True)
    traces=np.array(traces);direct=np.array(direct);measured_flux=float(sum(integral))
    mean=traces.mean(0)*measured_flux;stderr=traces.std(0,ddof=1)/np.sqrt(a.seeds)*measured_flux
    ref=measured_bin; rmse=np.sqrt(np.sum(omega*(mean-ref)**2)/np.sum(omega*ref**2))
    print('normalized_flux',measured_flux,'relative_solid_angle_weighted_RMSE',rmse,'source_lm_for_normalization',measured_flux/np.mean(escaped),flush=True)
    print('angle_deg traced_cd measured_cd traced_standard_error_cd')
    for i in range(36): print(f'{(edges[i]+edges[i+1])/2:.2f} {mean[i]:.6f} {ref[i]:.6f} {stderr[i]:.6f}')
    np.savetxt(a.output/'angular.csv',np.column_stack(((edges[:-1]+edges[1:])/2,mean,ref,stderr,direct.mean(0)*measured_flux)),delimiter=',',header='theta_deg,model_cd,measured_cd,seed_stderr_cd,direct_cd',comments='')
    result={'rays_per_seed':a.rays,'seeds':a.seeds,'escape_fraction':float(np.mean(escaped)),'back_fraction':float(np.mean(backs)),'filament_absorption_fraction':float(np.mean(blocks)),'truncation_fraction':float(np.mean(truncated)),'measured_forward_flux_lm':measured_flux,'source_flux_lm_for_normalization':float(measured_flux/np.mean(escaped)),'relative_angular_rmse':float(rmse),'model':'20 cylindrical Lambert segments, exact conical perfect mirror, black filament and top opening'}
    (a.output/'result.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
