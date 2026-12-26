"""Render CIE 171 4.1 illuminance at 49 points with measured or isotropic lamps.

Data: CIE's room summarized in the public RADIANCE validation report and Belgian
EPB official EULUMDAT files. C0=+Y; C90 sign is selectable because it is not
explicit in the room source. Sensors are cell-centred 7x7 at z=.8 m. Four lamp
positions, lumen ratings, and material reflectances are documented. Source is a
point far-field photometric approximation; walls are Lambertian. The reported
bands are rounded measurement bands, not exact measurements. No HDR photo or
sky is involved. Not an official CIE conformance test.
"""
from pathlib import Path
import argparse, csv, sys, tempfile
import numpy as np
try: import mitsuba as mi
except ImportError:
 sys.path.insert(0,str(Path(tempfile.gettempdir())/'mitsuba-rgltest'));import mitsuba as mi
import office_cie171_profile as profile
p=argparse.ArgumentParser();p.add_argument('--samples',type=int,default=131072);p.add_argument('--seed',type=int,default=73010);p.add_argument('--mode',choices=('measured','isotropic'),default='measured');p.add_argument('--azimuth-sign',type=int,choices=(-1,1),default=-1);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert a.samples>0
mi.set_variant('cuda_ad_mono');T=mi.ScalarTransform4f;w,h,z=6.78,6.72,3.24;tab,flux=profile.load();profile.register(mi,tab)
scene={'type':'scene','integrator':{'type':'path','max_depth':20,'rr_depth':5}}
def wall(name,center,rotation,scale,rho):
 transform=T.translate(center) @ T.rotate(rotation[0],rotation[1]) @ T.scale(scale)
 scene[name]={'type':'rectangle','to_world':transform,'bsdf':{'type':'twosided','material':{'type':'diffuse','reflectance':{'type':'uniform','value':rho}}}}
wall('floor',[w/2,h/2,0],([1,0,0],0),[w/2,h/2,1],.06)
wall('ceiling',[w/2,h/2,z],([1,0,0],180),[w/2,h/2,1],.7)
wall('x0',[0,h/2,z/2],([0,1,0],90),[z/2,h/2,1],.41)
wall('x1',[w,h/2,z/2],([0,1,0],-90),[z/2,h/2,1],.41)
wall('y0',[w/2,0,z/2],([1,0,0],-90),[w/2,z/2,1],.41)
wall('y1',[w/2,h,z/2],([1,0,0],90),[w/2,z/2,1],.41)
lamps=np.array([[w*.25,h*.25,3.14],[w*.25,h*.75,3.14],[w*.75,h*.25,3.14],[w*.75,h*.75,3.14]])
for i,(pos,lm) in enumerate(zip(lamps,flux)):
 if a.mode=='measured': scene[f'light{i}']={'type':'cie171_profile_point','index':i,'azimuth_sign':a.azimuth_sign,'nested_emitter':{'type':'point','position':pos.tolist(),'intensity':1.}}
 else:scene[f'light{i}']={'type':'point','position':pos.tolist(),'intensity':float(lm/(4*np.pi))}
s=mi.load_dict(scene)
points=np.array([[(j+.5)*w/7,(i+.5)*h/7,.8] for i in range(7) for j in range(7)])
outdir=points[:,None,:]-lamps[None,:,:];dist=np.linalg.norm(outdir,axis=2);height=lamps[None,:,2]-points[:,None,2]
if a.mode=='measured': I=np.stack([profile.intensity(tab,j,outdir[:,j,:],a.azimuth_sign) for j in range(4)],axis=1)
else:I=np.broadcast_to(flux[None,:]/(4*np.pi),(49,4))
direct=np.sum(I*height/dist**3,axis=1)
indirect=[];stderr=[]
for row in range(7):
 pts=points[7*row:7*row+7];rng=np.random.default_rng(a.seed+row);u=rng.random((len(pts)*a.samples,2));rad=np.sqrt(u[:,0]);phi=2*np.pi*u[:,1]
 dirs=np.column_stack((rad*np.cos(phi),rad*np.sin(phi),np.sqrt(1-u[:,0])));origin=np.repeat(pts,a.samples,axis=0)
 ray=mi.Ray3f();ray.o=mi.Point3f(mi.Float(origin[:,0]),mi.Float(origin[:,1]),mi.Float(origin[:,2]));ray.d=mi.Vector3f(mi.Float(dirs[:,0]),mi.Float(dirs[:,1]),mi.Float(dirs[:,2]));ray.time=0
 sampler=mi.load_dict({'type':'independent'});sampler.seed(a.seed+row,len(origin));result,hit=s.integrator().sample(s,sampler,ray);out=np.asarray(result,dtype=np.float64).reshape(len(pts),a.samples);assert np.isfinite(out).all()
 indirect.extend(np.pi*out.mean(axis=1));stderr.extend(np.pi*out.std(axis=1,ddof=1)/np.sqrt(a.samples));print('row',row+1,'of 7 finished',flush=True)
indirect=np.array(indirect);stderr=np.array(stderr);total=direct+indirect
refpath=Path(__file__).resolve().parents[1]/'experiments/simulation/73-cie171-49/measurement_bands.csv'
with refpath.open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
lo=np.array([float(r['lower_lx']) for r in rows]);hi=np.array([float(r['upper_lx']) for r in rows]);ref=(lo+hi)/2;delta=total-ref
print('mode',a.mode,'azimuth_sign',a.azimuth_sign,'samples_each',a.samples,'seed',a.seed)
print(f'measured_midpoint_mean {ref.mean():.9f} predicted_mean {total.mean():.9f} rmse_lx {np.sqrt(np.mean(delta**2)):.9f} mean_bias_percent {100*delta.mean()/ref.mean():.9f} in_measurement_band {np.sum((total>=lo)&(total<=hi))}/49')
print('stderr_lx median',np.median(stderr),'max',np.max(stderr),'direct_center_lx',direct[24],'predicted_center_lx',total[24],flush=True)
a.output.mkdir(parents=True,exist_ok=True);np.savez(a.output/'comparison.npz',points=points,measurement_low=lo,measurement_high=hi,direct=direct,indirect=indirect,predicted=total,mc_stderr=stderr,mode=a.mode,azimuth_sign=a.azimuth_sign,samples=a.samples,seed=a.seed)
