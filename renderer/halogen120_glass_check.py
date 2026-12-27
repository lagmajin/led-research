"""Small CPU-only counterexample: pinhole sensor behind a specular slab.

This tests supported path classes, not the full lamp, polarization or a
measurement of the OliNo device. It deliberately uses ideal geometry/BSDFs.
"""
from pathlib import Path
import json,time
import numpy as np
import office_realistic
import mitsuba as mi

mi.set_variant('llvm_ad_rgb')
T=mi.ScalarTransform4f
OUT=Path('renderer/output120-glass');OUT.mkdir(parents=True,exist_ok=True)

def scene(integrator, glass, diffuse, black_receiver=False, max_depth=10):
    sensor_z=1.5 if diffuse else 3.0
    target_z=2.0 if diffuse else 0.0
    obj={
      'type':'scene',
      'integrator':{'type':integrator,'max_depth':max_depth,'rr_depth':8},
      'sensor':{'type':'perspective','to_world':T.look_at(origin=[0,0,sensor_z],target=[0,0,target_z],up=[0,1,0]),'fov':20,
                'sampler':{'type':'independent','sample_count':1024},
                'film':{'type':'hdrfilm','width':16,'height':16,'pixel_format':'rgb','rfilter':{'type':'box'}}},
      'source':{'type':'rectangle','to_world':T.scale([1,1,1]),'emitter':{'type':'area','radiance':{'type':'rgb','value':[1,1,1]}}},
    }
    if glass:
        obj['slab']={'type':'cube','to_world':T.translate([0,0,1.0])@T.scale([3,3,.05]),'bsdf':{'type':'dielectric','int_ior':1.46,'ext_ior':1.0}}
    if diffuse:
        reflectance=[0,0,0] if black_receiver else [.6,.6,.6]
        obj['receiver']={'type':'rectangle','to_world':T.translate([0,0,2])@T.rotate([1,0,0],180)@T.scale([1,1,1]),'bsdf':{'type':'diffuse','reflectance':{'type':'rgb','value':reflectance}}}
    return mi.load_dict(obj)

def glass_before_receiver(integrator,black_receiver=False,max_depth=10):
    """Camera -> slab -> diffuse receiver -> off-axis area emitter."""
    ref=[0,0,0] if black_receiver else [.6,.6,.6]
    return mi.load_dict({'type':'scene',
      'integrator':{'type':integrator,'max_depth':max_depth,'rr_depth':8},
      'sensor':{'type':'perspective','to_world':T.look_at(origin=[0,0,3],target=[0,0,1],up=[0,1,0]),'fov':10,
        'sampler':{'type':'independent','sample_count':1024},'film':{'type':'hdrfilm','width':16,'height':16,'pixel_format':'rgb','rfilter':{'type':'box'}}},
      'slab':{'type':'cube','to_world':T.translate([0,0,2])@T.scale([3,3,.05]),'bsdf':{'type':'dielectric','int_ior':1.46,'ext_ior':1.0}},
      'receiver':{'type':'rectangle','to_world':T.translate([0,0,1])@T.scale([3,3,1]),'bsdf':{'type':'diffuse','reflectance':{'type':'rgb','value':ref}}},
      'source':{'type':'rectangle','to_world':T.translate([.8,0,1.5])@T.rotate([1,0,0],180)@T.scale([.3,.3,1]),'emitter':{'type':'area','radiance':{'type':'rgb','value':[1,1,1]}}}})

results={}
for kind in ('direct','diffuse'):
 for glass in (False,True):
  for integrator in ('path','ptracer'):
   key=f'{kind}_{"slab" if glass else "air"}_{integrator}'
   sc=scene(integrator,glass,kind=='diffuse');begin=time.perf_counter();arr=np.asarray(mi.render(sc,seed=12001,spp=1024))
   assert np.all(np.isfinite(arr))
   results[key]={'mean_rgb':arr.mean(axis=(0,1)).tolist(),'max_rgb':arr.max(axis=(0,1)).tolist(),'nonzero':int(np.count_nonzero(arr)),'seconds':time.perf_counter()-begin}
   np.save(OUT/(key+'.npy'),arr)
   print(key,results[key],flush=True)
for kind in ('direct','diffuse'):
 for glass in (False,True):
  key=f'{kind}_{"slab" if glass else "air"}'
  only=mi.render(scene('path',glass,kind=='diffuse',black_receiver=True),seed=12001,spp=1024)
  first=mi.render(scene('path',glass,kind=='diffuse',black_receiver=True,max_depth=1),seed=12001,spp=1024)
  correction=np.asarray(only)-np.asarray(first)
  results[key+'_candidate_delta_only']={'mean':float(correction.mean()),'min':float(correction.min()),'max':float(correction.max())}
  print(key+'_candidate_delta_only',results[key+'_candidate_delta_only'],flush=True)
for integrator in ('path','ptracer'):
    arr=np.asarray(mi.render(glass_before_receiver(integrator),seed=12001,spp=1024))
    results['glass_before_receiver_'+integrator]={'mean_rgb':arr.mean(axis=(0,1)).tolist(),'nonzero':int(np.count_nonzero(arr))}
    print('glass_before_receiver_'+integrator,results['glass_before_receiver_'+integrator],flush=True)
black=np.asarray(mi.render(glass_before_receiver('path',black_receiver=True),seed=12001,spp=1024))
results['glass_before_receiver_black_path']={'mean_rgb':black.mean(axis=(0,1)).tolist(),'nonzero':int(np.count_nonzero(black))}
print('glass_before_receiver_black_path',results['glass_before_receiver_black_path'],flush=True)
(OUT/'results.json').write_text(json.dumps(results,indent=2),encoding='utf8')

assert results['direct_slab_path']['mean_rgb'][1]>.8
assert results['direct_slab_ptracer']['nonzero']==0
assert results['diffuse_slab_ptracer']['mean_rgb'][1]>0
assert abs(results['direct_air_candidate_delta_only']['mean'])<1e-6
assert results['direct_slab_candidate_delta_only']['mean']>.8
assert abs(results['diffuse_slab_candidate_delta_only']['mean'])<1e-6
assert results['glass_before_receiver_path']['mean_rgb'][1]>.001
assert results['glass_before_receiver_ptracer']['nonzero']==0
assert results['glass_before_receiver_black_path']['nonzero']==0
