"""FHD GPU comparison for the isolated camera-glass-diffuse path class.

The ordinary path tracer is not BDPT. The particle tracer misses the tested
path class; its zero variance must not be interpreted as convergence.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
import office_realistic
import mitsuba as mi
from eye import encode,write_png

p=argparse.ArgumentParser();p.add_argument('--spp',type=int,default=16);p.add_argument('--passes',type=int,default=4);p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=1080);p.add_argument('--output',type=Path,default=Path('renderer/output121-fhd'));a=p.parse_args()
assert a.passes>=4 and a.passes%4==0 and a.spp>0
mi.set_variant('cuda_ad_rgb');T=mi.ScalarTransform4f;a.output.mkdir(parents=True,exist_ok=True)
def scene(kind):
 return mi.load_dict({'type':'scene','integrator':{'type':kind,'max_depth':10,'rr_depth':8},
 'sensor':{'type':'perspective','to_world':T.look_at(origin=[0,0,3],target=[0,0,1],up=[0,1,0]),'fov':10,'sampler':{'type':'independent','sample_count':a.spp},'film':{'type':'hdrfilm','width':a.width,'height':a.height,'pixel_format':'rgb','rfilter':{'type':'box'}}},
 'slab':{'type':'cube','to_world':T.translate([0,0,2])@T.scale([3,3,.05]),'bsdf':{'type':'dielectric','int_ior':1.46,'ext_ior':1.0}},
 'receiver':{'type':'rectangle','to_world':T.translate([0,0,1])@T.scale([3,3,1]),'bsdf':{'type':'diffuse','reflectance':{'type':'rgb','value':[.6,.6,.6]}}},
 'source':{'type':'rectangle','to_world':T.translate([.8,0,1.5])@T.rotate([1,0,0],180)@T.scale([.3,.3,1]),'emitter':{'type':'area','radiance':{'type':'rgb','value':[1,1,1]}}}})
data={}
for kind in ('path','ptracer'):
 sc=scene(kind);frames=[];times=[]
 for i in range(a.passes):
  start=time.perf_counter();arr=np.asarray(mi.render(sc,seed=12101+i,spp=a.spp));times.append(time.perf_counter()-start)
  assert np.all(np.isfinite(arr));frames.append(arr.copy());print(kind,i,times[-1],float(arr.mean()),flush=True)
 mean=np.mean(np.stack(frames),axis=0,dtype=np.float64).astype('float32');np.save(a.output/f'{kind}.npy',mean)
 write_png(a.output/f'{kind}.png',encode(np.maximum(mean,0),20.))
 quarters=[np.mean(np.stack(part),axis=0,dtype=np.float64) for part in np.array_split(frames,4)]
 noise=np.sqrt(np.mean(((((quarters[0]+quarters[1])-(quarters[2]+quarters[3]))/2)**2)/4))
 data[kind]={'pass_spp':a.spp,'passes':a.passes,'render_seconds':times,'total_render_seconds':float(sum(times)),'mean_rgb':mean.mean((0,1)).tolist(),'nonzero':int(np.count_nonzero(mean)),'split_noise_rms_rgb':float(noise)}
result={'width':a.width,'height':a.height,'variant':'cuda_ad_rgb','scene':'hypothetical camera→slab→diffuse→area light; not an actual halogen device','results':data,'warning':'ptracer misses this path class; its zero sample variance is not correctness. The camera path tracer is not BDPT and cannot generally solve light-side specular caustics.'}
(a.output/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result),flush=True)
