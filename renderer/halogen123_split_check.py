"""Small LLVM validation of conditional camera-delta path splitting."""
from pathlib import Path
import json
import numpy as np
import office_realistic
import mitsuba as mi
mi.set_variant('llvm_ad_rgb')
import halogen122_camera_plugin as plugin
plugin.register();T=mi.ScalarTransform4f
def scene(splits):
 integrator={'type':'path','max_depth':10,'rr_depth':8} if splits==0 else {'type':'first_nonnull_delta_122','max_depth':10,'rr_depth':8,'inner_splits':splits,'track_cap':True}
 return mi.load_dict({'type':'scene','integrator':integrator,
 'sensor':{'type':'perspective','to_world':T.look_at(origin=[0,0,3],target=[0,0,1],up=[0,1,0]),'fov':10,'sampler':{'type':'independent','sample_count':4096},'film':{'type':'hdrfilm','width':8,'height':8,'pixel_format':'rgb' if splits==0 else 'rgba','rfilter':{'type':'box'}}},
 'slab':{'type':'cube','to_world':T.translate([0,0,2])@T.scale([3,3,.05]),'bsdf':{'type':'dielectric','int_ior':1.46,'ext_ior':1.0}},
 'receiver':{'type':'rectangle','to_world':T.translate([0,0,1])@T.scale([3,3,1]),'bsdf':{'type':'diffuse','reflectance':{'type':'rgb','value':[.6,.6,.6]}}},
 'source':{'type':'rectangle','to_world':T.translate([.8,0,1.5])@T.rotate([1,0,0],180)@T.scale([.3,.3,1]),'emitter':{'type':'area','radiance':{'type':'rgb','value':[1,1,1]}}}})
scenes={s:scene(s) for s in (0,1,4)};rows=[]
for seed in range(12441,12457):
 row={'seed':seed}
 for splits,sc in scenes.items():
  x=np.asarray(mi.render(sc,seed=seed,spp=4096));assert np.isfinite(x).all()
  if splits:assert x.shape[-1]==4 and float(x[:,:,3].max())==0
  row[str(splits)]=float(x[:,:,:3].mean(dtype=np.float64))
 rows.append(row);print(json.dumps(row),flush=True)
results={}
for splits in (1,4):
 d=np.array([r[str(splits)]-r['0'] for r in rows]);results[str(splits)]={'mean_difference_to_path':float(d.mean()),'difference_se':float(d.std(ddof=1)/np.sqrt(len(d)))}
 assert abs(d.mean())<5*max(results[str(splits)]['difference_se'],1e-12)
out={'variant':'llvm_ad_rgb','spp':4096,'rows':rows,'summary':results,'limits':'Single ideal slab and diffuse receiver; statistical check is not a general unbiasedness proof.'}
p=Path('renderer/output123-split-check');p.mkdir(exist_ok=True);(p/'result.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps(results),flush=True)
