"""Forward trace of a hypothetical bent lead and closed, hollow quartz capsule.

The two shell surfaces carry opposite normals.  Lossless dielectric events use
unpolarized Fresnel sampling; the selected reflection/transmission branch has
unit photon weight.  Mirror and interface counts are kept separate.  All
geometry/IOR are assumptions, not measured properties of the GU10 sample.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
import office_realistic
import mitsuba as mi
import drjit as dr
import halogen114 as h
import halogen116_fit as fit
import halogen117_trace as previous
import halogen119_geometry as geometry

ROOT=Path(__file__).resolve().parent
IOR=geometry.GLASS_IOR
def build_scene(folder,facets,tilt,small,leads,glass):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);mirrorfile=folder/'mirror.ply'
    h.reflector_mesh(mirrorfile,n=facets,inner_top=small)
    obj={'type':'scene','mirror':{'type':'ply','filename':str(mirrorfile.resolve()),'bsdf':{'type':'conductor','material':'none'}},
         'back':{'type':'disk','to_world':mi.ScalarTransform4f.translate([0,0,.039])@mi.ScalarTransform4f.scale(small),'bsdf':{'type':'diffuse','reflectance':{'type':'uniform','value':0.}}}}
    points=previous.coil_points(tilt)
    for j in range(20):obj[f'wire{j:02}']={'type':'cylinder','p0':points[j].tolist(),'p1':points[j+1].tolist(),'radius':.00025,'bsdf':{'type':'diffuse','reflectance':{'type':'uniform','value':0.}}}
    capsule=folder/'capsule.ply'
    if glass:geometry.capsule_mesh(capsule)
    geometry.add_shapes(obj,mi,capsule,capsule=glass,lead=leads,tilt_deg=tilt)
    scene=mi.load_dict(obj)
    shapes={x.id():x for x in scene.shapes()};return scene,shapes['mirror'],shapes.get('capsule')


def trace_chunk(scene,mirror,capsule,pos,direction,random_seed=11901,max_events=64,*,with_exit=False):
    n=len(pos);p=mi.Point3f(pos[:,0],pos[:,1],pos[:,2]);d=mi.Vector3f(direction[:,0],direction[:,1],direction[:,2])
    active=dr.full(mi.Bool,True,n);exited=dr.full(mi.Bool,False,n);mirror_depth=dr.zeros(mi.UInt32,n);glass_depth=dr.zeros(mi.UInt32,n);step=dr.zeros(mi.UInt32,n);out=dr.zeros(mi.Vector3f,n)
    # Explicit independent values for each lane and interaction, on GPU.
    has_glass=capsule is not None
    rnd=mi.Float(np.random.default_rng(random_seed).random((max_events,n),dtype=np.float32).ravel()) if has_glass else None
    lane=dr.arange(mi.UInt32,n)
    def cond(p,d,active,exited,mirror_depth,glass_depth,step,out):return active&(step<max_events)
    def body(p,d,active,exited,mirror_depth,glass_depth,step,out):
        si=scene.ray_intersect(mi.Ray3f(p,d),active);te=dr.select(d.z<0,-p.z/d.z,dr.inf)
        escape=active&(d.z<0)&(te>=0)&(te<si.t);out=dr.select(escape,d,out);exited|=escape
        mirror_hit=active&~escape&si.is_valid()&(si.shape==mirror)
        glass_hit=active&~escape&si.is_valid()&(si.shape==capsule) if has_glass else dr.full(mi.Bool,False,n)
        reflected=d-2*dr.dot(d,si.n)*si.n
        if has_glass:
            is_enter=dr.dot(d,si.n)<0.;nf=dr.select(is_enter,si.n,-si.n);ci=dr.clip(-dr.dot(d,nf),0.,1.)
            eta=dr.select(is_enter,1./IOR,IOR);sin2=eta*eta*(1-ci*ci);tir=sin2>=1.;ct=dr.sqrt(dr.maximum(1-sin2,0.))
            rs=(eta*ci-ct)/dr.maximum(eta*ci+ct,1e-15);rp=(ci-eta*ct)/dr.maximum(ci+eta*ct,1e-15)
            fresnel=dr.select(tir,1.,.5*(rs*rs+rp*rp));u=dr.gather(mi.Float,rnd,step*n+lane,glass_hit)
            refl=mirror_hit|(glass_hit&(u<fresnel));trans=glass_hit&~refl
            refracted=eta*d+(eta*ci-ct)*nf
            newdir=dr.select(refl,reflected,dr.select(trans,refracted,d))
        else:
            newdir=reflected
        live=mirror_hit|glass_hit
        p=dr.select(live,si.p+1e-8*newdir,p);d=dr.select(live,newdir,d)
        mirror_depth=dr.select(mirror_hit,mirror_depth+1,mirror_depth);glass_depth=dr.select(glass_hit,glass_depth+1,glass_depth)
        return p,d,live,exited,mirror_depth,glass_depth,step+1,out
    p,d,active,exited,mirror_depth,glass_depth,step,out=dr.while_loop((p,d,active,exited,mirror_depth,glass_depth,step,out),cond,body,mode='symbolic',max_iterations=max_events)
    dr.eval(exited,active,mirror_depth,glass_depth,out);mask=np.asarray(exited)
    dirs=np.stack((np.asarray(out.x)[mask],np.asarray(out.y)[mask],np.asarray(out.z)[mask]),axis=1)
    result=dirs,np.asarray(mirror_depth)[mask],np.asarray(glass_depth)[mask],int(np.count_nonzero(np.asarray(active)))
    if with_exit:
        # p is frozen at the last vertex when the ray escapes toward z=0.
        last=np.asarray(p).T[mask].astype(float)
        return (*result,last[:,:2]-last[:,2:]*dirs[:,:2]/dirs[:,2:])
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--rays',type=int,default=100000);p.add_argument('--seed',type=int,default=11901);p.add_argument('--facets',type=int,default=24);p.add_argument('--tilt',type=float,default=5.);p.add_argument('--events',type=int,default=64);p.add_argument('--leads',action='store_true');p.add_argument('--glass',action='store_true');p.add_argument('--output',type=Path,default=ROOT/'output119-gpu');a=p.parse_args()
    if a.rays<1 or a.events<1:p.error('rays and events must be positive')
    mi.set_variant('cuda_ad_spectral');a.output.mkdir(parents=True,exist_ok=True)
    scene,mirror,capsule=build_scene(a.output,a.facets,a.tilt,.0065,a.leads,a.glass)
    pos,direction=previous.sample_rays(a.rays,a.seed,a.tilt)
    start=time.perf_counter();dirs,md,gd,remaining=trace_chunk(scene,mirror,capsule,pos,direction,a.seed+10000,a.events);elapsed=time.perf_counter()-start
    wave=np.arange(380.,731.);sp=h.gamma_chart_spectrum(wave);cmf=np.loadtxt(ROOT.parent/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
    phot=sp*np.interp(wave,cmf[:,0],cmf[:,2]);rho=h.nist_al_reflectance(wave);den=np.trapezoid(phot,wave);weights=np.array([np.trapezoid(phot*rho**j,wave)/den for j in range(a.events+1)])
    ref,flux=fit.reference();theta=np.rad2deg(np.arccos(np.clip(-dirs[:,2],-1,1)));weight=weights[md];hist=np.histogram(theta,bins=fit.ANGLES,weights=weight)[0];escaped=weight.sum()/a.rays
    model=hist/fit.OMEGA/a.rays*(flux/escaped)
    np.savetxt(a.output/'angular.csv',np.column_stack(((fit.ANGLES[:-1]+fit.ANGLES[1:])/2,model,ref)),delimiter=',',header='theta_deg,model_cd,measured_cd',comments='')
    result={'rays':a.rays,'seed':a.seed,'facets':a.facets,'tilt_deg':a.tilt,'events':a.events,'leads':a.leads,'glass':a.glass,'ior_assumed':IOR,'capsule_outer_radius_m':geometry.R_OUT,'capsule_inner_radius_m':geometry.R_OUT-geometry.THICKNESS,'capsule_half_cylinder_m':geometry.HALF_STRAIGHT,'elapsed_s_including_jit':elapsed,'escaped_count':len(dirs),'remaining_count':remaining,'weighted_escape':float(escaped),'source_lm':float(flux/escaped),'full_rmse':fit.score(model,ref,np.arange(36)),'odd_rmse':fit.score(model,ref,np.arange(1,36,2)),'glass_interactions_mean_on_escaped':float(gd.mean()) if len(gd) else None}
    print(json.dumps(result,indent=2));(a.output/'result.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
