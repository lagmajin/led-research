"""Compare diffuse-only and builtin path tracers in an all-diffuse scene."""
from pathlib import Path
import json
import numpy as np
import office_realistic
import mitsuba as mi
mi.set_variant('cuda_ad_spectral')
import office_debug_integrator
scene={'type':'scene','integrator':{'type':'path','max_depth':4,'rr_depth':5},'sensor':{'type':'perspective','to_world':mi.ScalarTransform4f.look_at(origin=[0,0,0],target=[0,0,3],up=[0,1,0]),'fov':40.,'sampler':{'type':'independent','sample_count':64},'film':{'type':'hdrfilm','width':32,'height':32,'pixel_format':'rgb','rfilter':{'type':'box'}}},'target':{'type':'rectangle','to_world':mi.ScalarTransform4f.translate([0,0,3]) @ mi.ScalarTransform4f.rotate([0,1,0],180) @ mi.ScalarTransform4f.scale(2),'bsdf':{'type':'diffuse','reflectance':{'type':'uniform','value':.6}}},'light':{'type':'point','position':[0,1,1],'intensity':{'type':'uniform','value':10.}}}
office_debug_integrator.register();p=mi.load_dict(scene);scene['integrator']['type']='debug_diffuse_first';d=mi.load_dict(scene)
means=[]
for i in range(12):
 a=np.asarray(mi.render(p,seed=200+i,spp=64));b=np.asarray(mi.render(d,seed=300+i,spp=64));means.append([float(a.mean()),float(b.mean())])
m=np.array(means);diff=m[:,1].mean()-m[:,0].mean();se=np.sqrt(m[:,0].var(ddof=1)/len(m)+m[:,1].var(ddof=1)/len(m));print('builtin_mean',m[:,0].mean(),'debug_mean',m[:,1].mean(),'difference',diff,'combined_se',se,'z',diff/se);assert abs(diff)<5*se
out=Path(__file__).resolve().parent/'output-debug80-validation';out.mkdir(exist_ok=True);(out/'lambert.json').write_text(json.dumps({'means':means},indent=2),encoding='utf8')

# Roughplastic contains both lobes. Both partitions and full are independent;
# camera cannot see the point emitter, so no unclassified emission remains.
scene['target']['bsdf']={'type':'roughplastic','alpha':.25,'diffuse_reflectance':{'type':'uniform','value':.6}}
scene['integrator']={'type':'path','max_depth':4,'rr_depth':5};p=mi.load_dict(scene)
scene['integrator']['type']='debug_diffuse_first';scene['integrator']['remainder']=False;d=mi.load_dict(scene)
scene['integrator']['remainder']=True;r=mi.load_dict(scene)
means=[]
for i in range(12):
 images=[np.asarray(mi.render(obj,seed=400+100*j+i,spp=64)) for j,obj in enumerate((p,d,r))]
 means.append([float(x.mean()) for x in images])
m=np.array(means);diff=m[:,1].mean()+m[:,2].mean()-m[:,0].mean();se=np.sqrt(np.sum(m.var(axis=0,ddof=1)/len(m)));print('roughplastic full diffuse remainder',*m.mean(axis=0),'difference',diff,'combined_se',se,'z',diff/se);assert abs(diff)<5*se
(out/'roughplastic.json').write_text(json.dumps({'means':means},indent=2),encoding='utf8')

# With only environment emission visible, the diffuse pass must be black and
# the complementary pass must retain camera-visible emission.
empty={'type':'scene','sensor':scene['sensor'],'env':{'type':'constant','radiance':{'type':'uniform','value':1}},'integrator':{'type':'path','max_depth':4}}
p=mi.load_dict(empty);empty['integrator']={'type':'debug_diffuse_first','max_depth':4,'remainder':False};d=mi.load_dict(empty);empty['integrator']['remainder']=True;r=mi.load_dict(empty)
img=[np.asarray(mi.render(obj,seed=800,spp=64)) for obj in (p,d,r)];print('visible_emission diffuse_max',np.max(abs(img[1])),'remainder_max_difference',np.max(abs(img[0]-img[2])));assert np.max(abs(img[1]))==0 and np.max(abs(img[0]-img[2]))<1e-6
