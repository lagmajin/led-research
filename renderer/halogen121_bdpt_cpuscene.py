"""Tiny Mitsuba comparison for the planar source connection toy scene."""
from pathlib import Path
import json,time
import numpy as np
import office_realistic
import mitsuba as mi

mi.set_variant('llvm_ad_rgb');T=mi.ScalarTransform4f;out=Path('renderer/output121-bdpt');out.mkdir(exist_ok=True)
def make(integrator):
 return mi.load_dict({'type':'scene','integrator':{'type':integrator,'max_depth':4,'rr_depth':8},
 'sensor':{'type':'perspective','to_world':T.look_at(origin=[0,0,-.5],target=[0,0,-1],up=[0,1,0]),'fov':.001,'sampler':{'type':'independent','sample_count':262144},'film':{'type':'hdrfilm','width':1,'height':1,'pixel_format':'rgb','rfilter':{'type':'box'}}},
 'slab':{'type':'cube','to_world':T.translate([0,0,.1])@T.scale([100,100,.1]),'bsdf':{'type':'dielectric','int_ior':1.46,'ext_ior':1.0}},
 'receiver':{'type':'rectangle','to_world':T.translate([0,0,-1])@T.scale([3,3,1]),'bsdf':{'type':'diffuse','reflectance':{'type':'rgb','value':[.6,.6,.6]}}},
 'source':{'type':'rectangle','to_world':T.translate([.5,0,1.2])@T.rotate([1,0,0],180)@T.scale([.3,.3,1]),'emitter':{'type':'area','radiance':{'type':'rgb','value':[1,1,1]}}}})
rows=[]
for kind in ('path','ptracer'):
 scene=make(kind)
 for seed in range(12131,12139):
  start=time.perf_counter();x=np.asarray(mi.render(scene,seed=seed,spp=262144));seconds=time.perf_counter()-start
  row={'integrator':kind,'seed':seed,'value':float(x.mean()),'seconds':seconds};rows.append(row);print(row,flush=True)
for kind in ('path','ptracer'):
 vals=np.array([r['value'] for r in rows if r['integrator']==kind]);print(kind,'mean',vals.mean(),'seed_sd',vals.std(ddof=1),'mean_se',vals.std(ddof=1)/np.sqrt(len(vals)))
(out/'cpuscene.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
