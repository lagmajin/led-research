"""Approximate CIE 171 4.1 measured room with isotropic point sources.

Measured four lamp fluxes, room dimensions and grey reflectance from public
RADIANCE validation report. Lamp angular photometry is unavailable here;
isotropic points are explicitly an approximation. Sensor positions are inferred
from the figure as cell-centred 7x7; only centre and corners are compared to
published measurement bands. Unit-lumen/steradian is treated as candela; mono
path tracing yields illuminance in lux for spectrally neutral reflectors.
"""
from pathlib import Path
import argparse, sys, tempfile
import numpy as np
try: import mitsuba as mi
except ImportError:
 sys.path.insert(0,str(Path(tempfile.gettempdir())/'mitsuba-rgltest'));import mitsuba as mi
p=argparse.ArgumentParser();p.add_argument('--samples',type=int,default=65536);p.add_argument('--seed',type=int,default=72021);p.add_argument('--output',type=Path,default=Path('renderer/output-cie171-approx'));a=p.parse_args()
assert a.samples>0
mi.set_variant('cuda_ad_mono');T=mi.ScalarTransform4f;w,h,z=6.78,6.72,3.24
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
lamps=np.array([[w*.25,h*.25,3.14],[w*.75,h*.25,3.14],[w*.25,h*.75,3.14],[w*.75,h*.75,3.14]])
flux=np.array([2182.,2196.,2203.,2182.]);intensity=flux/(4*np.pi)
for i,(pos,cd) in enumerate(zip(lamps,intensity)):
 scene['light'+str(i)]={'type':'point','position':pos.tolist(),'intensity':{'type':'uniform','value':float(cd)}}
s=mi.load_dict(scene)
# Approximate cell-centred grid points from room-plan illustration, not surveyed positions.
points=np.array([[w/14,h/14,.8],[13*w/14,h/14,.8],[w/14,13*h/14,.8],[13*w/14,13*h/14,.8],[w/2,h/2,.8]])
# Measurement-band limits published in the independent report; centre/corners only.
lo=np.array([65,67,66,66,105.]); hi=np.array([85,87,86,86,137.]);ref=(lo+hi)/2
v=lamps[None,:,:]-points[:,None,:];dist=np.linalg.norm(v,axis=2);direct=np.sum(intensity[None,:]*v[:,:,2]/dist**3,axis=1)
rng=np.random.default_rng(a.seed);u=rng.random((len(points)*a.samples,2));r=np.sqrt(u[:,0]);phi=2*np.pi*u[:,1];dirs=np.column_stack((r*np.cos(phi),r*np.sin(phi),np.sqrt(1-u[:,0])))
orig=np.repeat(points,a.samples,axis=0);ray=mi.Ray3f();ray.o=mi.Point3f(mi.Float(orig[:,0]),mi.Float(orig[:,1]),mi.Float(orig[:,2]));ray.d=mi.Vector3f(mi.Float(dirs[:,0]),mi.Float(dirs[:,1]),mi.Float(dirs[:,2]));ray.time=0
sampler=mi.load_dict({'type':'independent'});sampler.seed(a.seed,len(orig));result,hit=s.integrator().sample(s,sampler,ray);out=np.asarray(result,dtype=np.float64).reshape(len(points),a.samples);assert np.isfinite(out).all()
indirect=np.pi*out.mean(axis=1);se=np.pi*out.std(axis=1,ddof=1)/np.sqrt(a.samples);total=direct+indirect
print('point measured_band_low measured_band_high midpoint_estimate direct indirect predicted stderr relative_error_percent')
for label,l,h0,ref0,d,ind,pred,e in zip(['corner_1','corner_2','corner_3','corner_4','centre'],lo,hi,ref,direct,indirect,total,se):
 print(f'{label} {l:.1f} {h0:.1f} {ref0:.3f} {d:.6f} {ind:.6f} {pred:.6f} {e:.6f} {100*(pred/ref0-1):.6f}')
delta=total-ref
print(f'five_point midpoint_mean {ref.mean():.6f} predicted_mean {total.mean():.6f} rmse {np.sqrt(np.mean(delta**2)):.6f} mean_bias_percent {100*np.mean(delta)/np.mean(ref):.6f} in_reported_measurement_band {np.sum((total>=lo)&(total<=hi))}/5')
print('lamp I(phi,theta) unknown: isotropic approximation; source positions and sensor positions approximated; not a conformance test')
a.output.mkdir(parents=True,exist_ok=True);np.savez(a.output/'comparison.npz',points=points,measurement_low=lo,measurement_high=hi,direct=direct,indirect=indirect,predicted=total,mc_stderr=se)
