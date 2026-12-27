"""CPU proof-of-concept for camera-first delta path partition (not BDPT).

Only paths whose *first* camera-side BSDF sample is ideal delta are sampled.
Directly visible emission is deliberately excluded and left to ptracer.
The nested path integrator receives max_depth-1 and rr_depth-1.  This assumes
the particle integrator already covers complementary camera paths, including
directly visible emission, and that sensor connections through delta surfaces
are unsupported.  Scene lights/media, null events, emitter/environment cases,
mixed BSDF lobe PDFs, and overlapping support need separate verification.
This file is a CPU-only minimum-scene test, not an office correction.
"""
from pathlib import Path
import json
import numpy as np
import office_realistic
import mitsuba as mi
import drjit as dr

mi.set_variant('llvm_ad_rgb');T=mi.ScalarTransform4f
import halogen122_camera_plugin as improved
improved.register()
OUT=Path('renderer/output122-camera');OUT.mkdir(parents=True,exist_ok=True)

class FirstDelta(mi.SamplingIntegrator):
 def __init__(self,props):
  super().__init__(props)
  self.inner=mi.load_dict({'type':'path','max_depth':9,'rr_depth':7})
 def sample(self,scene,sampler,ray,medium=None,active=True):
  si=scene.ray_intersect(ray,active);valid=active&si.is_valid()
  bsdf=si.bsdf();ctx=mi.BSDFContext()
  bs,w=bsdf.sample(ctx,si,sampler.next_1d(valid),sampler.next_2d(valid),valid)
  chosen=valid&mi.has_flag(bs.sampled_type,mi.BSDFFlags.Delta)&(bs.pdf>0)
  next_ray=si.spawn_ray(si.to_world(bs.wo))
  result,hit=self.inner.sample(scene,sampler,next_ray,medium,chosen)
  return dr.select(chosen,w*result,mi.Color3f(0)),chosen&hit

mi.register_integrator('first_delta_122',lambda props:FirstDelta(props))
def scene(kind,case):
 directly=case in ('air_direct','glass_direct','thin_direct','thin_then_glass_direct','air_env','glass_env');sensor_z=3.;target_z=0. if directly else 1.
 obj={'type':'scene','integrator':{'type':kind} if kind.startswith('first_') else {'type':kind,'max_depth':10,'rr_depth':8},
  'sensor':{'type':'perspective','to_world':T.look_at(origin=[0,0,sensor_z],target=[0,0,target_z],up=[0,1,0]),'fov':10,
    'sampler':{'type':'independent','sample_count':4096},'film':{'type':'hdrfilm','width':16,'height':16,'pixel_format':'rgb','rfilter':{'type':'box'}}}}
 if case in ('thin_direct','thin_diffuse'):obj['slab']={'type':'rectangle','to_world':T.translate([0,0,2])@T.scale([3,3,1]),'bsdf':{'type':'thindielectric','int_ior':1.46,'ext_ior':1.0}}
 elif case not in ('air_direct','air_env'):obj['slab']={'type':'cube','to_world':T.translate([0,0,2])@T.scale([3,3,.05]),'bsdf':{'type':'dielectric','int_ior':1.46,'ext_ior':1.0}}
 if case=='thin_then_glass_direct':obj['thin_cover']={'type':'rectangle','to_world':T.translate([0,0,2.5])@T.scale([3,3,1]),'bsdf':{'type':'thindielectric','int_ior':1.46,'ext_ior':1.0}}
 if case in ('air_env','glass_env'):
  obj['environment']={'type':'constant','radiance':{'type':'rgb','value':[1,1,1]}}
 elif directly:
  obj['source']={'type':'rectangle','to_world':T.scale([3,3,1]),'emitter':{'type':'area','radiance':{'type':'rgb','value':[1,1,1]}}}
 else:
  obj['receiver']={'type':'rectangle','to_world':T.translate([0,0,1])@T.scale([3,3,1]),'bsdf':{'type':'diffuse','reflectance':{'type':'rgb','value':[.6,.6,.6]}}}
  obj['source']={'type':'rectangle','to_world':T.translate([.8,0,1.5])@T.rotate([1,0,0],180)@T.scale([.3,.3,1]),'emitter':{'type':'area','radiance':{'type':'rgb','value':[1,1,1]}}}
 return mi.load_dict(obj)

results={}
for case in ('air_direct','glass_direct','glass_diffuse','thin_direct','thin_diffuse','thin_then_glass_direct','air_env','glass_env'):
 results[case]={}
 for kind in ('path','ptracer','first_delta_122','first_nonnull_delta_122'):
  sc=scene(kind,case);arr=np.asarray(mi.render(sc,seed=12201,spp=4096)).copy()
  assert np.isfinite(arr).all();results[case][kind]={'mean':float(arr.mean()),'max':float(arr.max()),'nonzero':int(np.count_nonzero(arr))}
  print(case,kind,results[case][kind],flush=True)
  np.save(OUT/f'{case}-{kind}.npy',arr)
out={'variant':'llvm_ad_rgb','spp':4096,'seed':12201,'results':results,'warning':'First delta camera class only; overlap and complementary support must be verified for a general scene; not a production unbiasedness proof.'}
(OUT/'result.json').write_text(json.dumps(out,indent=2),encoding='utf8')
assert results['air_direct']['first_delta_122']['nonzero']==0
assert results['glass_direct']['first_delta_122']['mean']>.8
assert results['glass_diffuse']['first_delta_122']['mean']>.001
assert results['thin_direct']['first_nonnull_delta_122']['mean']<.01
assert results['thin_diffuse']['first_nonnull_delta_122']['mean']<.001
assert results['thin_then_glass_direct']['first_nonnull_delta_122']['mean']>.7

def complex_scene(kind,mixed):
 """Glass and clear parts; two indirect emitters plus visible emitter."""
 surface={'type':'dielectric','int_ior':1.46,'ext_ior':1.0}
 if mixed:surface={'type':'blendbsdf','weight':.5,'bsdf_0':{'type':'diffuse','reflectance':{'type':'rgb','value':[.6,.6,.6]}},'bsdf_1':surface}
 def area(loc,r,rotation=180):
  return {'type':'rectangle','to_world':T.translate(loc)@T.rotate([1,0,0],rotation)@T.scale([r,r,1]),'emitter':{'type':'area','radiance':{'type':'rgb','value':[1,1,1]}}}
 return mi.load_dict({'type':'scene','integrator':{'type':kind} if kind.startswith('first_') else {'type':kind,'max_depth':10,'rr_depth':8},
  'sensor':{'type':'perspective','to_world':T.look_at(origin=[0,0,4],target=[0,0,0],up=[0,1,0]),'fov':35,'sampler':{'type':'independent','sample_count':4096},'film':{'type':'hdrfilm','width':24,'height':24,'pixel_format':'rgb','rfilter':{'type':'box'}}},
  'partial_glass':{'type':'cube','to_world':T.translate([-.7,0,2])@T.scale([.7,3,.05]),'bsdf':surface},
  'receiver':{'type':'rectangle','to_world':T.scale([3,3,1]),'bsdf':{'type':'diffuse','reflectance':{'type':'rgb','value':[.6,.6,.6]}}},
  'lamp_left':area([-.7,.3,1.1],.3),'lamp_right':area([.65,.3,1.1],.3),'visible_emitter':area([.45,-.55,1.5],.16,0)})

complex_results={}
for label,mixed in [('partial_glass',False),('mixed_first_surface',True)]:
 scenes={k:complex_scene(k,mixed) for k in ('path','ptracer','first_delta_122','first_nonnull_delta_122')}
 rows=[]
 for seed in range(12221,12229):
  means={}
  for kind,sc in scenes.items():
   img=np.asarray(mi.render(sc,seed=seed,spp=4096));assert np.isfinite(img).all();means[kind]=float(img.mean())
  means['difference']=means['ptracer']+means['first_delta_122']-means['path'];means['difference_improved']=means['ptracer']+means['first_nonnull_delta_122']-means['path'];rows.append({'seed':seed,**means})
  print(label,seed,means,flush=True)
 diffs=np.array([r['difference'] for r in rows]);complex_results[label]={'rows':rows,'difference_mean':float(diffs.mean()),'difference_se':float(diffs.std(ddof=1)/np.sqrt(len(diffs)))}
 print(label,'difference_mean',diffs.mean(),'difference_se',diffs.std(ddof=1)/np.sqrt(len(diffs)),flush=True)
(OUT/'complex_results.json').write_text(json.dumps(complex_results,indent=2),encoding='utf8')

thin_results={}
for case in ('thin_direct','thin_diffuse','thin_then_glass_direct','air_env','glass_env'):
 scenes={k:scene(k,case) for k in ('path','ptracer','first_nonnull_delta_122')};rows=[]
 for seed in range(12231,12239):
  means={k:float(np.asarray(mi.render(sc,seed=seed,spp=4096)).mean()) for k,sc in scenes.items()}
  means['difference']=means['ptracer']+means['first_nonnull_delta_122']-means['path'];rows.append({'seed':seed,**means})
 d=np.array([r['difference'] for r in rows]);thin_results[case]={'rows':rows,'difference_mean':float(d.mean()),'difference_se':float(d.std(ddof=1)/np.sqrt(len(d)))}
 print(case,'difference_mean',d.mean(),'difference_se',d.std(ddof=1)/np.sqrt(len(d)),flush=True)
(OUT/'thin_results.json').write_text(json.dumps(thin_results,indent=2),encoding='utf8')

# Targeted higher-sample comparison, to investigate the 8-seed thin->glass
# discrepancy. ptracer is zero for this ideal slab in the preceding test.
target_scenes={k:scene(k,'thin_then_glass_direct') for k in ('path','first_nonnull_delta_122')};target=[]
for seed in range(12301,12333):
 means={k:float(np.asarray(mi.render(sc,seed=seed,spp=8192)).mean()) for k,sc in target_scenes.items()}
 target.append({'seed':seed,**means,'difference':means['first_nonnull_delta_122']-means['path']})
d=np.array([r['difference'] for r in target]);summary={'spp':8192,'rows':target,'difference_mean':float(d.mean()),'difference_se':float(d.std(ddof=1)/np.sqrt(len(d)))}
print('thin_then_glass_direct extended',summary['difference_mean'],summary['difference_se'],flush=True)
(OUT/'thin_extended.json').write_text(json.dumps(summary,indent=2),encoding='utf8')

def cap_scene(count):
 obj={'type':'scene','integrator':{'type':'first_nonnull_delta_122','null_cap':4,'track_cap':True},
 'sensor':{'type':'perspective','to_world':T.look_at(origin=[0,0,3],target=[0,0,0],up=[0,1,0]),'fov':10,
           'sampler':{'type':'independent','sample_count':16},'film':{'type':'hdrfilm','width':8,'height':8,'pixel_format':'rgba','rfilter':{'type':'box'}}},
 'source':{'type':'rectangle','to_world':T.scale([3,3,1]),'emitter':{'type':'area','radiance':{'type':'rgb','value':[1,1,1]}}}}
 for i in range(count):obj[f'null{i}']={'type':'rectangle','to_world':T.translate([0,0,2.5-i*.1])@T.scale([3,3,1]),'bsdf':{'type':'null'}}
 return mi.load_dict(obj)
caps={}
for count in (2,5):
 arr=np.asarray(mi.render(cap_scene(count),seed=12271,spp=16));assert arr.shape[-1]==4
 caps[str(count)]={'mean_alpha_cap_hit':float(arr[:,:,3].mean())};print('null_cap',count,caps[str(count)],flush=True)
assert caps['2']['mean_alpha_cap_hit']==0 and caps['5']['mean_alpha_cap_hit']>.99
(OUT/'cap_test.json').write_text(json.dumps(caps,indent=2),encoding='utf8')
