import sys,tempfile,time
from pathlib import Path
import numpy as np
sys.path[:0]=[tempfile.gettempdir()+'/rhino3dm-led-research',tempfile.gettempdir()+'/mitsuba-rgltest','renderer']
import mitsuba as mi, rhino3dm as rh, office_window as ow, office_render as rr
from eye import write_png
from display_transform import pixels
mi.set_variant('cuda_ad_spectral'); dest=Path('renderer/office_window_preview');dest.mkdir(exist_ok=True);rr.scene_meshes(dest/'meshes');ow.write_glazing(rh,dest/'meshes/window.ply')
sc={'type':'scene','integrator':{'type':'path','max_depth':8,'rr_depth':5},'sensor':{'type':'perspective','to_world':mi.ScalarTransform4f.look_at(origin=[5.5,19.4,19.75],target=[1.15,22.,19.4],up=[0,0,1]),'fov':65.,'sampler':{'type':'independent','sample_count':128},'film':{'type':'hdrfilm','width':320,'height':180,'pixel_format':'rgb','rfilter':{'type':'box'}}}}
for name in ['ceiling','chairs','couch','cupboard','desk_legs','desk','door','floor','walls','monitors','frame']:
 sc[name]={'type':'ply','filename':str(dest/'meshes'/ (name+'.ply')),'bsdf':{'type':'twosided','material':{'type':'diffuse','reflectance':rr.spectrum(rr.DATA/('T70_office_'+name+'.csv'))}}}
sc['window']=ow.diffuse_daylight_entry(mi,dest/'meshes/window.ply',scale=.04)
t=time.time();scene=mi.load_dict(sc);img=np.asarray(mi.render(scene,seed=41,spp=128));print('seconds',time.time()-t,'mean',img.mean((0,1)),'nonzero',(img.max(2)>1e-7).sum());assert np.isfinite(img).all() and img.mean() > 0
write_png(dest/'image.png',pixels(img,20,'shoulder'))
