"""Small CUDA spectral checks of the experimental camera-delta pass."""
from pathlib import Path
import json,time
import numpy as np
import office_realistic
import mitsuba as mi
mi.set_variant('cuda_ad_spectral')
import halogen122_camera_plugin as plugin
plugin.register();T=mi.ScalarTransform4f
out=Path('renderer/output122-camera-gpu');out.mkdir(exist_ok=True)
def make(integrator,thin,glass,splits=1):
 integrator_dict={'type':integrator,'max_depth':10,'rr_depth':8}
 if integrator=='first_nonnull_delta_122':integrator_dict.update({'track_cap':True,'null_cap':128,'inner_splits':splits})
 scene={'type':'scene','integrator':integrator_dict,
 'sensor':{'type':'perspective','to_world':T.look_at(origin=[0,0,3],target=[0,0,0],up=[0,1,0]),'fov':10,
 'sampler':{'type':'independent','sample_count':2048},'film':{'type':'hdrfilm','width':32,'height':32,'pixel_format':'rgba' if integrator=='first_nonnull_delta_122' else 'rgb','rfilter':{'type':'box'}}},
 'source':{'type':'rectangle','to_world':T.scale([3,3,1]),'emitter':{'type':'area','radiance':{'type':'uniform','value':1}}}}
 if thin:scene['thin']={'type':'rectangle','to_world':T.translate([0,0,2.5])@T.scale([3,3,1]),'bsdf':{'type':'thindielectric','int_ior':1.46,'ext_ior':1.0}}
 if glass:scene['slab']={'type':'cube','to_world':T.translate([0,0,2])@T.scale([3,3,.05]),'bsdf':{'type':'dielectric','int_ior':1.46,'ext_ior':1.0}}
 return mi.load_dict(scene)
rows={}
for label,thin,glass in [('air',False,False),('thin',True,False),('thin_glass',True,True)]:
 rows[label]={}
 for label_kind,kind,splits in [('path','path',1),('ptracer','ptracer',1),('first_nonnull_delta_122','first_nonnull_delta_122',1),('split4','first_nonnull_delta_122',4)]:
  scene=make(kind,thin,glass,splits);start=time.perf_counter();x=np.asarray(mi.render(scene,seed=12291,spp=2048)).copy();seconds=time.perf_counter()-start
  assert np.isfinite(x).all();entry={'mean_rgb':x[:,:,:3].mean((0,1),dtype=np.float64).tolist(),'seconds_wall':seconds}
  if x.shape[-1]==4:entry['max_null_cap_alpha']=float(x[:,:,3].max())
  rows[label][label_kind]=entry;print(label,label_kind,json.dumps(entry),flush=True)
 assert rows[label]['first_nonnull_delta_122']['max_null_cap_alpha']==0
 assert rows[label]['split4']['max_null_cap_alpha']==0
if not np.max(np.abs(np.array(rows['thin_glass']['path']['mean_rgb'])-np.array(rows['thin_glass']['first_nonnull_delta_122']['mean_rgb'])))<.02:raise AssertionError('thin/glass delta correction disagrees with path')
if not np.max(np.abs(np.array(rows['thin_glass']['path']['mean_rgb'])-np.array(rows['thin_glass']['split4']['mean_rgb'])))<.02:raise AssertionError('split correction disagrees with path')
result={'variant':'cuda_ad_spectral','width':32,'height':32,'spp':2048,'seed':12291,'results':rows,'warning':'CPU/GPU samples do not prove general complementary support; first-non-null correction is experimental.'}
(out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
