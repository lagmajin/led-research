"""Mixed spectral lighting with CC0 furniture in the Task 70 office."""
from pathlib import Path
import argparse,sys,time,json
import numpy as np
import office_realistic as office
import mitsuba as mi
p=argparse.ArgumentParser();p.add_argument('--lamp',choices=('fluorescent','neon'),required=True);p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=1080);p.add_argument('--spp',type=int,default=512);p.add_argument('--depth',type=int,default=24);p.add_argument('--seed',type=int,default=750);p.add_argument('--output',type=Path,required=True);p.add_argument('--asset-pbr',action='store_true');p.add_argument('--geometry-cache',action='store_true');p.add_argument('--prepare-only',action='store_true');p.add_argument('--cc0-chair',action='store_true');p.add_argument('--sampler',choices=('independent','ldsampler','multijitter'),default='independent');p.add_argument('--passes',type=int,default=1);p.add_argument('--debug-implementation',choices=('legacy','split'),default='split');p.add_argument('--debug-diffuse',action='store_true');p.add_argument('--debug-remainder',action='store_true');p.add_argument('--emitter',choices=('all','tube00','tube01','tube10','tube11','desk'),default='all');p.add_argument('--lights',choices=('both','ceiling','desk'),default='both');p.add_argument('--lamp-facing',choices=('toward','away'),default='toward');p.add_argument('--desk-ratio',type=float,default=.15);p.add_argument('--uniform',action='store_true');p.add_argument('--cc0-monitor',action='store_true');p.add_argument('--glass',action='store_true');p.add_argument('--cc0-sofa',action='store_true');p.add_argument('--filter',choices=('box','gaussian'),default='box');p.add_argument('--camera',choices=('office','lounge'),default='office');p.add_argument('--segments',type=int,default=8);a=p.parse_args()
a.cc0_monitor=True;a.cc0_sofa=True;a.glass=True;a.filter='gaussian'
if min(a.width,a.height,a.spp,a.segments,a.passes)<1 or a.depth<2 or not np.isfinite(a.desk_ratio) or a.desk_ratio<=0:p.error('invalid render settings')
if a.debug_diffuse and a.debug_remainder:p.error('choose only one debug pass')
if (a.emitter=='desk' and a.lights=='ceiling') or (a.emitter.startswith('tube') and a.lights=='desk'):p.error('selected emitter is disabled by --lights')
preprocess_start=time.perf_counter();a.output.mkdir(parents=True,exist_ok=True);mi.set_variant('cuda_ad_spectral')
if mi.load_dict({'type':a.sampler,'sample_count':a.spp}).sample_count()!=a.spp:p.error('sampler changes the requested sample count; choose a supported spp')
if a.geometry_cache:
 import office_mixed_cache
 meshdir,extra,cache_hit=office_mixed_cache.prepare(lamp_facing=a.lamp_facing,chair=a.cc0_chair)
 monitor_mesh,monitor_texture=meshdir/'cc0_monitor.ply',meshdir/'cc0_monitor_diffuse.png'
 sofa_mesh,sofa_texture=meshdir/'cc0_sofa.ply',meshdir/'cc0_sofa_diffuse.png'
 if a.cc0_chair:chair_mesh,chair_texture=meshdir/'cc0_chair.ply',meshdir/'cc0_chair_diffuse.png'
else:
 meshdir=a.output/'meshes';office.scene_meshes(meshdir)
 if a.cc0_monitor:
  import office_asset_monitor
  monitor_mesh,monitor_texture=office_asset_monitor.prepare(meshdir)
 if a.cc0_sofa:
  import office_asset_sofa
  sofa_mesh,sofa_texture=office_asset_sofa.prepare(meshdir)
 if a.cc0_chair:
  import office_asset_chair
  chair_mesh,chair_texture=office_asset_chair.prepare(meshdir)
 import office_mixed_assets
 extra=office_mixed_assets.prepare(meshdir,lamp_facing=a.lamp_facing)
base=Path(__file__).resolve().parent;source=np.loadtxt(base/'local-data'/('hdm-kf55.csv' if a.lamp=='fluorescent' else 'getty-neon-reference.csv'),delimiter=',');ref=np.loadtxt(office.DATA/'Fluorescent_840.csv',delimiter=',',skiprows=1);cmf=np.loadtxt(base.parent/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
w=np.arange(380.,731.);y=np.interp(w,cmf[:,0],cmf[:,2]);v=np.interp(w,source[:,0],source[:,1]);norm=np.trapezoid(np.interp(w,ref[:,0],ref[:,1])*y,w)/np.trapezoid(v*y,w);v*=norm*3.
spec={'type':'regular','wavelength_min':380.,'wavelength_max':730.,'values':', '.join(str(float(x)) for x in v)}
camera=(([5.5,19.4,19.75],[2.7,21.2,19.7]) if a.camera=='office' else ([3.0,22.35,19.35],[3.65,23.4,18.65]))
scene={'type':'scene','integrator':{'type':'path','max_depth':a.depth,'rr_depth':5},'sensor':{'type':'perspective','to_world':mi.ScalarTransform4f.look_at(origin=camera[0],target=camera[1],up=[0,0,1]),'fov':75.,'sampler':{'type':a.sampler,'sample_count':a.spp},'film':{'type':'hdrfilm','width':a.width,'height':a.height,'pixel_format':'rgb','rfilter':({'type':'box'} if a.filter=='box' else {'type':'gaussian','stddev':.6})}}}
if a.debug_diffuse or a.debug_remainder:
 if a.debug_implementation=='legacy':
  import office_debug_integrator
  office_debug_integrator.register();scene['integrator']['type']='debug_diffuse_first'
 else:
  import office_debug_split
  office_debug_split.register();scene['integrator']['type']='debug_diffuse_split'
 scene['integrator']['remainder']=a.debug_remainder
for name in ['ceiling','chairs','couch','cupboard','desk_legs','desk','door','floor','walls','monitors','frame']:
 if name=='couch' and a.cc0_sofa:continue
 reflectance=office.spectrum(office.DATA/('T70_office_'+name+'.csv'),.9 if name in ('floor','desk') else 1.)
 material=({'type':'roughplastic','alpha':.15,'diffuse_reflectance':reflectance} if name in ('floor','desk') else {'type':'diffuse','reflectance':reflectance})
 scene[name]={'type':'ply','filename':str(meshdir/(name+'.ply')),'bsdf':{'type':'twosided','material':material}}
if a.cc0_chair:
 scene['cc0_chair']={'type':'ply','filename':str(chair_mesh),'bsdf':{'type':'twosided','material':{'type':'roughplastic','alpha':.3,'diffuse_reflectance':{'type':'bitmap','filename':str(chair_texture)}}}}
if a.cc0_sofa:
 scene['cc0_sofa']={'type':'ply','filename':str(sofa_mesh),'bsdf':{'type':'twosided','material':{'type':'roughplastic','alpha':.3,'diffuse_reflectance':{'type':'bitmap','filename':str(sofa_texture)}}}}
if a.cc0_monitor:
 scene['cc0_monitor']={'type':'ply','filename':str(monitor_mesh),'bsdf':{'type':'twosided','material':{'type':'roughplastic','alpha':.2,'diffuse_reflectance':{'type':'bitmap','filename':str(monitor_texture)}}}}
if a.glass:
 import office_window
 if not a.geometry_cache:office_window.write_glazing(office.rh,meshdir/'window.ply')
 scene['glazing']={'type':'ply','filename':str(meshdir/'window.ply'),'bsdf':{'type':'thindielectric','int_ior':1.52,'ext_ior':1.0}}
 print('window glass: ideal thin dielectric, assumed ior 1.52; no thickness/absorption',flush=True)
# CC0 objects retain geometry and base-color only; no claim of measured spectra.
if a.asset_pbr:
 import office_pbr_assets
 pbr=office_pbr_assets.prepare(a.output/'pbr-maps')
for key,alpha in [('desk',.2),('table',.2),('monitor',.2),('lamp_body',.25)]:
 mesh,tex=extra[key]
 material={'type':'roughplastic','alpha':alpha,'diffuse_reflectance':{'type':'bitmap','filename':str(tex)}}
 if a.asset_pbr and key in pbr:
  rough,metal=pbr[key];material={'type':'principled','base_color':{'type':'bitmap','filename':str(tex)},'roughness':{'type':'bitmap','filename':str(rough),'raw':True},'metallic':({'type':'bitmap','filename':str(metal),'raw':True} if metal else 0.)}
 scene['extra_'+key]={'type':'ply','filename':str(mesh),'bsdf':{'type':'twosided','material':material}}
# CIE illuminant A is a calculated representative tungsten SPD, not this lamp's measurement.
import hashlib,urllib.request
cie=base/'local-data/CIE_std_illum_A_1nm.csv';url='https://files.cie.co.at/Publications-datasets/CIE_std_illum_A_1nm.csv'
if not cie.exists():cie.write_bytes(urllib.request.urlopen(url,timeout=60).read())
assert hashlib.md5(cie.read_bytes()).hexdigest()=='ed0e4effb55d82b950c0912b6278a9d1'
A=np.loadtxt(cie,delimiter=',');warm=np.interp(w,A[:,0],A[:,1]);tube_area=4*2*np.pi*.016*1.2
warm*=np.trapezoid(v*y,w)/np.trapezoid(warm*y,w)*(a.desk_ratio*tube_area/extra['emitter_area'])
warm_spec={'type':'regular','wavelength_min':380.,'wavelength_max':730.,'values':', '.join(str(float(z)) for z in warm)}
lamp_mesh,_=extra['lamp_emitter'];lamp={'type':'ply','filename':str(lamp_mesh),'bsdf':{'type':'diffuse','reflectance':{'type':'uniform','value':0.}}}
if a.lights in ('both','desk') and a.emitter in ('all','desk'):lamp['emitter']={'type':'area','radiance':warm_spec}
scene['desk_lamp_emitter']=lamp
print('light selection',a.lights,'desk emitted photopic / tubes',a.desk_ratio,'luminous mesh area',extra['emitter_area'],flush=True)
# Assumed opaque end sections and axial brightness variation; not a measurement.
# Segment source radiances are normalized so total emitted spectral flux is
# identical to the previous continuous 1.2 m side cylinder (caps do not emit).
length=1.2;radius=.016;end=.04;active=length-2*end
u=(np.arange(a.segments)+.5)/a.segments
weights=np.ones_like(u) if a.uniform else 1-.45*np.exp(-np.minimum(u,1-u)/.12)+.12*np.cos(4*np.pi*u)
weights*=length/(active*weights.mean())
assert np.all(weights>0) and abs(active/length*weights.mean()-1)<1e-12
for ix,x in enumerate((2.19,4.39)):
 for iy,y0 in enumerate((19.99,21.49)):
  for j,weight in enumerate(weights):
   p0=y0+end+active*j/a.segments;p1=y0+end+active*(j+1)/a.segments
   segment_spec=dict(spec);segment_spec['values']=', '.join(str(float(z*weight)) for z in v)
   tube={'type':'cylinder','p0':[x,p0,20.86],'p1':[x,p1,20.86],'radius':radius,'bsdf':{'type':'diffuse','reflectance':{'type':'uniform','value':0.}}}
   if a.lights in ('both','ceiling') and a.emitter in ('all',f'tube{ix}{iy}'):tube['emitter']={'type':'area','radiance':segment_spec}
   scene[f'tube{ix}{iy}segment{j}']=tube
  for k,(lo,hi) in enumerate(((y0,y0+end),(y0+length-end,y0+length))):
   scene[f'end{ix}{iy}{k}']={'type':'cylinder','p0':[x,lo,20.86],'p1':[x,hi,20.86],'radius':radius,'bsdf':{'type':'diffuse','reflectance':{'type':'uniform','value':.08}}}
   # Opaque disks close both ends; axis y, normal faces outward.
   q=lo if k==0 else hi;rotation=90 if k==0 else -90
   scene[f'cap{ix}{iy}{k}']={'type':'disk','to_world':mi.ScalarTransform4f.translate([x,q,20.86]) @ mi.ScalarTransform4f.rotate([1,0,0],rotation) @ mi.ScalarTransform4f.scale(radius),'bsdf':{'type':'twosided','material':{'type':'diffuse','reflectance':{'type':'uniform','value':.08}}}}
print('lamp',a.lamp,'normalization',norm,'four segmented Lambert cylinders; assumed axial variation and opaque ends, equal photopic flux',flush=True)
preprocess_seconds=time.perf_counter()-preprocess_start;print('preprocess_seconds',preprocess_seconds,flush=True)
if a.prepare_only:
 (a.output/'profile.json').write_text(json.dumps({'preprocess_seconds':preprocess_seconds,'cache':a.geometry_cache,'cache_hit':cache_hit if a.geometry_cache else False},indent=2),encoding='utf8');sys.exit(0)
t=time.perf_counter();s=mi.load_dict(scene);scene_setup_seconds=time.perf_counter()-t;print('scene_setup_seconds',scene_setup_seconds,flush=True)
pass_seconds=[]
for i in range(a.passes):
 seed=a.seed+i;t=time.perf_counter();img=np.asarray(mi.render(s,seed=seed,spp=a.spp));elapsed=time.perf_counter()-t;pass_seconds.append(elapsed);assert np.isfinite(img).all();print('seed',seed,'render_seconds',elapsed,'meanRGB',img.mean(axis=(0,1)),flush=True)
 out=a.output/('room_linear.npy' if a.passes==1 else f'pass-{seed}.npy');np.save(out,img)
 if a.debug_diffuse or a.debug_remainder:mi.Bitmap(np.asarray(img,dtype=np.float32)).write(str(out.with_suffix('.exr')))
 if a.passes==1:
  from eye import write_png,encode
  write_png(a.output/'preview.png',encode(np.maximum(img,0),20.))
(a.output/'profile.json').write_text(json.dumps({'preprocess_seconds':preprocess_seconds,'scene_setup_seconds':scene_setup_seconds,'render_seconds':pass_seconds,'width':a.width,'height':a.height,'spp':a.spp,'sampler':a.sampler,'lights':a.lights,'emitter':a.emitter,'asset_pbr':a.asset_pbr,'debug_implementation':a.debug_implementation,'debug_diffuse':a.debug_diffuse,'debug_remainder':a.debug_remainder,'cc0_chair':a.cc0_chair,'cache':a.geometry_cache,'cache_hit':cache_hit if a.geometry_cache else False},indent=2),encoding='utf8')
print('saved',a.output,flush=True)
