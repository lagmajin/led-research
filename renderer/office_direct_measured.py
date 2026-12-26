"""Render direct illumination of measured BRDF and compare to RGL RAW points.

Four spectral channels; camera and source angles match each RAW tuple. Unit
normal irradiance directional light makes the returned radiance numerically
f_r*cos(theta_source) in sr^-1. RAW points were used to fit the BSDF, so this
is an end-to-end implementation check, not holdout or room/photo validation.
"""
from pathlib import Path
import argparse,sys,tempfile
import numpy as np
from office_brdf_raw_check import raw_measurements,verified,RAW_NAME,RAW_SHA,BSDF_NAME,BSDF_SHA
try: import mitsuba as mi
except ImportError:
 sys.path.insert(0,str(Path(tempfile.gettempdir())/'mitsuba-rgltest'));import mitsuba as mi
p=argparse.ArgumentParser(description=__doc__);tmp=Path(tempfile.gettempdir());p.add_argument('--raw',type=Path,default=tmp/RAW_NAME);p.add_argument('--bsdf',type=Path,default=tmp/BSDF_NAME);p.add_argument('--count',type=int,default=32);p.add_argument('--plugin',choices=('measured','measured_fixed'),default='measured');p.add_argument('--plugin-root',type=Path,default=tmp/'office_brdf_normal_repro');p.add_argument('--normal',action='store_true');args=p.parse_args()
raw=verified(args.raw,RAW_SHA,10_000_000);verified(args.bsdf,BSDF_SHA,8_000_000);w,angles,values=raw_measurements(raw);idx=np.array([np.argmin(abs(w-z)) for z in (450,550,650,700)])
mask=((angles[:,1]==0) if args.normal else ((angles[:,1]>10)&(angles[:,1]<70)))&(angles[:,3]>10)&(angles[:,3]<70)&np.all(values[:,idx]>1e-4,axis=1)&np.all(np.isfinite(values[:,idx]),axis=1)
ids=np.flatnonzero(mask);assert 1<=args.count<=len(ids);chosen=ids[np.linspace(0,len(ids)-1,args.count,dtype=int)]
mi.set_variant('cuda_ad_spectral');
if args.plugin=='measured_fixed': mi.file_resolver().prepend(str(args.plugin_root))
obs=[];render=[]
for pos,ix in enumerate(chosen):
 pi,ti,po,to=np.deg2rad(angles[ix]);view=np.array([np.sin(ti)*np.cos(pi),np.sin(ti)*np.sin(pi),np.cos(ti)]);source=np.array([np.sin(to)*np.cos(po),np.sin(to)*np.sin(po),np.cos(to)])
 scene=mi.load_dict({'type':'scene','integrator':{'type':'direct'},'plane':{'type':'rectangle','bsdf':{'type':args.plugin,'filename':str(args.bsdf.resolve())}},'sun':{'type':'directional','direction':(-source).tolist(),'irradiance':{'type':'uniform','value':1.}}})
 ray=mi.Ray3f();ray.o=mi.Point3f(*map(float,view));ray.d=mi.Vector3f(*map(float,-view));ray.time=0;ray.wavelengths=mi.Spectrum(*[float(w[i]) for i in idx]);sampler=mi.load_dict({'type':'independent'});sampler.seed(72000+pos,1)
 a,hit=scene.integrator().sample(scene,sampler,ray);assert np.array(hit).all();render.append(np.array(a).reshape(4));obs.append(values[ix,idx])
a=np.asarray(render,dtype=np.float64);b=np.asarray(obs,dtype=np.float64);assert np.isfinite(a).all();err=a-b
print('measurement colodur_kalahari_2a rendered_direct plugin',args.plugin,'normal',args.normal,'pairs',len(chosen),'wavelengths_nm',w[idx])
for j in range(4): print(f'wavelength_nm {w[idx[j]]:.3f} mean_raw {b[:,j].mean():.9f} mean_render {a[:,j].mean():.9f} mae {np.mean(np.abs(err[:,j])):.9f} max_abs {np.max(np.abs(err[:,j])):.9f}')
rr=np.sqrt(np.mean(err**2)/np.mean(b**2));print(f'all_channels_relative_rmse {rr:.12f} max_abs {np.max(np.abs(err)):.9f} quantity f_cos [sr^-1]')
if not args.normal: assert rr<.01 and np.max(np.abs(err))<.01
print('same RAW points used to build processed BRDF: no holdout, no illumination/photo validation')
