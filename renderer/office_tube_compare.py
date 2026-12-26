"""Spectral path tracing of equal-flux ideal cylindrical lamps in Task 70 office."""
from pathlib import Path
import argparse,sys,time
import numpy as np
import office_realistic as office
import mitsuba as mi
p=argparse.ArgumentParser();p.add_argument('--lamp',choices=('fluorescent','neon'),required=True);p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=1080);p.add_argument('--spp',type=int,default=512);p.add_argument('--depth',type=int,default=24);p.add_argument('--seed',type=int,default=750);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
if min(a.width,a.height,a.spp)<1 or a.depth<2:p.error('invalid render settings')
a.output.mkdir(parents=True,exist_ok=True);office.scene_meshes(a.output/'meshes');mi.set_variant('cuda_ad_spectral')
base=Path(__file__).resolve().parent;source=np.loadtxt(base/'local-data'/('hdm-kf55.csv' if a.lamp=='fluorescent' else 'getty-neon-reference.csv'),delimiter=',');ref=np.loadtxt(office.DATA/'Fluorescent_840.csv',delimiter=',',skiprows=1);cmf=np.loadtxt(base.parent/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
w=np.arange(380.,731.);y=np.interp(w,cmf[:,0],cmf[:,2]);v=np.interp(w,source[:,0],source[:,1]);norm=np.trapezoid(np.interp(w,ref[:,0],ref[:,1])*y,w)/np.trapezoid(v*y,w);v*=norm*3.
spec={'type':'regular','wavelength_min':380.,'wavelength_max':730.,'values':', '.join(str(float(x)) for x in v)}
scene={'type':'scene','integrator':{'type':'path','max_depth':a.depth,'rr_depth':5},'sensor':{'type':'perspective','to_world':mi.ScalarTransform4f.look_at(origin=[5.5,19.4,19.75],target=[2.3,21.1,20.2],up=[0,0,1]),'fov':75.,'sampler':{'type':'independent','sample_count':a.spp},'film':{'type':'hdrfilm','width':a.width,'height':a.height,'pixel_format':'rgb','rfilter':{'type':'box'}}}}
for name in ['ceiling','chairs','couch','cupboard','desk_legs','desk','door','floor','walls','monitors','frame']:
 reflectance=office.spectrum(office.DATA/('T70_office_'+name+'.csv'),.9 if name in ('floor','desk') else 1.)
 material=({'type':'roughplastic','alpha':.15,'diffuse_reflectance':reflectance} if name in ('floor','desk') else {'type':'diffuse','reflectance':reflectance})
 scene[name]={'type':'ply','filename':str(a.output/'meshes'/(name+'.ply')),'bsdf':{'type':'twosided','material':material}}
# Ideal bare cylinders: 4 tubes, length 1.2 m, radius 0.016 m.
# Identical geometry and photopic intensity; no claim of measured angular emission.
for ix,x in enumerate((2.19,4.39)):
 for iy,y0 in enumerate((19.99,21.49)):
  scene[f'tube{ix}{iy}']={'type':'cylinder','p0':[x,y0,20.86],'p1':[x,y0+1.2,20.86],'radius':.016,'emitter':{'type':'area','radiance':spec}}
print('lamp',a.lamp,'normalization',norm,'four Lambert cylinders; assumed angular profile, equal photopic flux',flush=True)
t=time.perf_counter();s=mi.load_dict(scene);img=np.asarray(mi.render(s,seed=a.seed,spp=a.spp));assert np.isfinite(img).all();print('render_seconds',time.perf_counter()-t,'meanRGB',img.mean(axis=(0,1)),flush=True);np.save(a.output/'room_linear.npy',img)
from eye import write_png,encode
write_png(a.output/'preview.png',encode(np.maximum(img,0),20.));print('saved',a.output,flush=True)
