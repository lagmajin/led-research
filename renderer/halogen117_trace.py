"""Mitsuba CUDA forward trace of a polygon reflector and tilted filament."""
from pathlib import Path
import argparse,json,time
import numpy as np
import office_realistic
import mitsuba as mi
import drjit as dr
import halogen114 as h
import halogen116_fit as fit

ROOT=Path(__file__).resolve().parent

def coil_points(tilt_deg):
    theta=np.arange(21)*2*np.pi/5
    p=np.stack((.002*np.cos(theta),.002*np.sin(theta),.022+np.arange(21)*.00055),axis=1)
    a=np.deg2rad(tilt_deg);R=np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
    center=np.array([0.,0.,.0275]);return (p-center)@R.T+center

def sample_rays(count,seed,tilt_deg):
    # Identical random samples are rotated with the wire for paired comparisons.
    rng=np.random.default_rng(seed);p=coil_points(0);seg=np.diff(p,axis=0);length=np.linalg.norm(seg,axis=1);axes=seg/length[:,None]
    ids=rng.choice(20,size=count,p=length/length.sum());axis=axes[ids]
    b=np.cross(axis,[0,0,1]);b/=np.linalg.norm(b,axis=1)[:,None];c=np.cross(axis,b)
    phi=rng.uniform(0,2*np.pi,count);n=b*np.cos(phi)[:,None]+c*np.sin(phi)[:,None]
    pos=p[ids]+rng.random(count)[:,None]*seg[ids]+.00025*n
    tangent=np.cross(axis,n);u=rng.random(count);az=rng.uniform(0,2*np.pi,count)
    direction=np.sqrt(1-u)[:,None]*n+np.sqrt(u)[:,None]*(axis*np.cos(az)[:,None]+tangent*np.sin(az)[:,None])
    a=np.deg2rad(tilt_deg);R=np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
    center=np.array([0.,0.,.0275]);pos=(pos-center)@R.T+center;direction=direction@R.T
    return (pos+1e-8*direction).astype('float32'),direction.astype('float32')

def build_scene(path,segments,tilt,small):
    h.reflector_mesh(path,n=segments,inner_top=small)
    obj={'type':'scene','mirror':{'type':'ply','filename':str(path.resolve()),'bsdf':{'type':'conductor','material':'none'}},
         'back':{'type':'disk','to_world':mi.ScalarTransform4f.translate([0,0,.039])@mi.ScalarTransform4f.scale(small),
                 'bsdf':{'type':'diffuse','reflectance':{'type':'uniform','value':0}}}}
    p=coil_points(tilt)
    for j in range(20):
        obj[f'wire{j:02d}']={'type':'cylinder','p0':p[j].tolist(),'p1':p[j+1].tolist(),'radius':.00025,'bsdf':{'type':'diffuse','reflectance':{'type':'uniform','value':0}}}
    scene=mi.load_dict(obj)
    mirror=next(x for x in scene.shapes() if x.id()=='mirror')
    return scene,mirror

def trace_chunk(scene,mirror,pos,direction):
    p=mi.Point3f(pos[:,0],pos[:,1],pos[:,2]);d=mi.Vector3f(direction[:,0],direction[:,1],direction[:,2]);n=len(pos)
    active=dr.full(mi.Bool,True,n);exited=dr.full(mi.Bool,False,n);depth=dr.zeros(mi.UInt32,n)
    outx=dr.zeros(mi.Float,n);outy=dr.zeros(mi.Float,n);outz=dr.zeros(mi.Float,n)
    for _ in range(32):
        si=scene.ray_intersect(mi.Ray3f(p,d),active)
        te=dr.select(d.z<0,-p.z/d.z,dr.inf)
        escape=active&(d.z<0)&(te>=0)&(te<si.t)
        outx=dr.select(escape,d.x,outx);outy=dr.select(escape,d.y,outy);outz=dr.select(escape,d.z,outz);exited|=escape
        reflective=active&~escape&si.is_valid()&(si.shape==mirror)
        direction_new=d-2*dr.dot(d,si.n)*si.n
        p=dr.select(reflective,si.p+1e-8*direction_new,p);d=dr.select(reflective,direction_new,d)
        depth=dr.select(reflective,depth+1,depth);active=reflective
    dr.eval(exited,active,depth,outx,outy,outz)
    mask=np.asarray(exited);remaining=int(np.count_nonzero(np.asarray(active)))
    dirs=np.stack((np.asarray(outx)[mask],np.asarray(outy)[mask],np.asarray(outz)[mask]),axis=1)
    return dirs,np.asarray(depth)[mask],remaining

def main():
    p=argparse.ArgumentParser();p.add_argument('--rays',type=int,default=100000);p.add_argument('--seed',type=int,default=11701)
    p.add_argument('--segments',type=int,default=24);p.add_argument('--tilt-deg',type=float,default=5.)
    p.add_argument('--loop',choices=('symbolic','legacy'),default='symbolic')
    p.add_argument('--small-radius-mm',type=float,default=6.5);p.add_argument('--output',type=Path,default=ROOT/'output117-gpu')
    a=p.parse_args()
    if a.rays<1 or a.segments<3 or not 2.5<a.small_radius_mm<20:p.error('invalid geometry')
    a.output.mkdir(parents=True,exist_ok=True);mi.set_variant('cuda_ad_spectral')
    start=time.perf_counter();scene,mirror=build_scene(a.output/'mirror.ply',a.segments,a.tilt_deg,a.small_radius_mm/1000);setup=time.perf_counter()-start
    start=time.perf_counter();pos,direction=sample_rays(a.rays,a.seed,a.tilt_deg);sampling=time.perf_counter()-start
    if a.loop=='symbolic':
        from halogen118_trace import trace_chunk as runner
    else:
        runner=trace_chunk
    start=time.perf_counter();dirs,depth,remaining=runner(scene,mirror,pos,direction);elapsed=time.perf_counter()-start
    wave=np.arange(380.,731.);sp=h.gamma_chart_spectrum(wave)
    cmf=np.loadtxt(ROOT.parent/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
    phot=sp*np.interp(wave,cmf[:,0],cmf[:,2]);rho=h.nist_al_reflectance(wave);den=np.trapezoid(phot,wave)
    weights=np.array([np.trapezoid(phot*rho**j,wave)/den for j in range(33)])
    ref,flux=fit.reference();theta=np.rad2deg(np.arccos(np.clip(-dirs[:,2],-1,1)));weight=weights[depth]
    hist=np.histogram(theta,bins=fit.ANGLES,weights=weight)[0];escaped=weight.sum()/a.rays
    model=hist/fit.OMEGA/a.rays*(flux/escaped);rmse=fit.score(model,ref,np.arange(36));odd=fit.score(model,ref,np.arange(1,36,2))
    np.savetxt(a.output/'angular.csv',np.column_stack(((fit.ANGLES[:-1]+fit.ANGLES[1:])/2,model,ref)),delimiter=',',header='theta_deg,model_cd,measured_cd',comments='')
    result={'rays':a.rays,'seed':a.seed,'segments':a.segments,'tilt_deg':a.tilt_deg,'small_radius_mm':a.small_radius_mm,'loop':a.loop,'setup_s':setup,'sample_cpu_s':sampling,'trace_wall_s_including_jit':elapsed,'escaped_count':len(dirs),'remaining_count':remaining,'weighted_escape':float(escaped),'source_lm':float(flux/escaped),'full_rmse':rmse,'odd_rmse':odd}
    print(json.dumps(result,indent=2),flush=True);(a.output/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')

if __name__=='__main__':main()
