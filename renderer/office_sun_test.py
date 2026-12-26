"""Small Task70 sunny-window integration test; spectral GPU."""
from pathlib import Path
import argparse
import tempfile,sys
sys.path[:0]=[tempfile.gettempdir()+'/mitsuba-rgltest',tempfile.gettempdir()+'/rhino3dm-led-research']
import numpy as np
import mitsuba as mi, rhino3dm as rh
import office_realistic as rr
import office_directional_window as ow
import office_light
from eye import write_png
from display_transform import pixels
mi.set_variant('cuda_ad_spectral');office_light.register();ow.register(mi)
p=argparse.ArgumentParser();p.add_argument('--sun-scale',type=float,default=.14);p.add_argument('--output',type=Path,default=Path('renderer/output-office-sun-test'));args=p.parse_args()
out=args.output;rr.scene_meshes(out/'meshes')
scene={'type':'scene','integrator':{'type':'path','max_depth':12},'sensor':{'type':'perspective','to_world':mi.ScalarTransform4f.look_at(origin=[5.5,19.4,19.75],target=[1.15,22,19.4],up=[0,0,1]),'fov':65.,'sampler':{'type':'independent','sample_count':128},'film':{'type':'hdrfilm','width':480,'height':270,'pixel_format':'rgb','rfilter':{'type':'box'}}}}
for name in ['ceiling','chairs','couch','cupboard','desk_legs','desk','door','floor','walls','monitors','frame']:
 reflectance=rr.spectrum(rr.DATA/('T70_office_'+name+'.csv'),.9 if name in ('floor','desk') else 1.)
 material=({'type':'roughplastic','alpha':.15,'diffuse_reflectance':reflectance} if name in ('floor','desk') else {'type':'diffuse','reflectance':reflectance})
 scene[name]={'type':'ply','filename':str(out/'meshes'/(name+'.ply')),'bsdf':{'type':'twosided','material':material}}
scene['emitter']={'type':'ply','filename':str(out/'meshes/emitter.ply'),'emitter':{'type':'office_measured_area','nested_emitter':{'type':'area','radiance':rr.spectrum(rr.DATA/'Fluorescent_840.csv')}}}
scene.update(ow.scene_entries(mi,sun_scale=args.sun_scale));s=mi.load_dict(scene);office_light.prepare_scene(s);ow.prepare_scene(s)
a=np.array(mi.render(s,seed=40,spp=128));assert np.isfinite(a).all();np.save(out/'linear.npy',a);write_png(out/'sun.png',pixels(a,35,'shoulder'));print('means',a.mean((0,1)),'max',a.max())
