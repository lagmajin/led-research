"""Mixed spectral lighting with CC0 furniture in the Task 70 office."""
from pathlib import Path
import argparse,sys,time,json
import numpy as np
import office_realistic as office
import mitsuba as mi
p=argparse.ArgumentParser();p.add_argument('--camera-model',choices=('pinhole','thinlens'),default='pinhole');p.add_argument('--f-number',type=float,default=16.);p.add_argument('--sensor-width-mm',type=float,default=36.);p.add_argument('--focus-distance',type=float,default=None);p.add_argument('--lamp',choices=('fluorescent','neon'),required=True);p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=1080);p.add_argument('--spp',type=int,default=512);p.add_argument('--depth',type=int,default=24);p.add_argument('--seed',type=int,default=750);p.add_argument('--output',type=Path,required=True);p.add_argument('--asset-pbr',action='store_true');p.add_argument('--geometry-cache',action='store_true');p.add_argument('--prepare-only',action='store_true');p.add_argument('--cc0-chair',action='store_true');p.add_argument('--sampler',choices=('independent','ldsampler','multijitter'),default='independent');p.add_argument('--passes',type=int,default=1);p.add_argument('--debug-implementation',choices=('legacy','split'),default='split');p.add_argument('--debug-diffuse',action='store_true');p.add_argument('--debug-remainder',action='store_true');p.add_argument('--emitter',choices=('all','tube00','tube01','tube10','tube11','desk'),default='all');p.add_argument('--lights',choices=('both','ceiling','desk'),default='both');p.add_argument('--lamp-facing',choices=('toward','away'),default='toward');p.add_argument('--desk-ratio',type=float,default=.15);p.add_argument('--uniform',action='store_true');p.add_argument('--cc0-monitor',action='store_true');p.add_argument('--glass',action='store_true');p.add_argument('--cc0-sofa',action='store_true');p.add_argument('--filter',choices=('box','gaussian'),default='box');p.add_argument('--camera',choices=('office','lounge'),default='office');p.add_argument('--segments',type=int,default=8);p.add_argument('--photometry-mode',choices=('measured','lambert'),default='measured');p.add_argument('--probe-samples',type=int,default=0);p.add_argument('--probe-grid',type=int,default=64);p.add_argument('--desk-lm',type=float,default=400.);a=p.parse_args()
a.cc0_monitor=True;a.cc0_sofa=True;a.glass=True;a.filter='gaussian'
if min(a.width,a.height,a.spp,a.segments,a.passes)<1 or a.depth<2 or not np.isfinite(a.desk_ratio) or a.desk_ratio<=0:p.error('invalid render settings')
if a.emitter != 'all':p.error('individual-emitter selection is not supported')
if not np.isfinite(a.desk_lm) or a.desk_lm <= 0:p.error('desk-lm must be finite and positive')
if a.probe_samples and a.lights != 'ceiling' and a.photometry_mode != 'measured':p.error('mixed probes require measured LED mode')
if a.probe_samples < 0 or a.probe_samples == 1 or a.probe_grid < 1:p.error('invalid probe sampling settings')
if a.debug_diffuse and a.debug_remainder:p.error('choose only one debug pass')
if not np.isfinite(a.f_number) or a.f_number<=0 or not np.isfinite(a.sensor_width_mm) or a.sensor_width_mm<=0 or (a.focus_distance is not None and (not np.isfinite(a.focus_distance) or a.focus_distance<=0)):p.error('invalid lens parameters')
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
if a.camera_model=='thinlens':
 focal_mm=a.sensor_width_mm/(2*np.tan(np.deg2rad(75.)/2));focus=a.focus_distance if a.focus_distance is not None else float(np.linalg.norm(np.asarray(camera[1])-np.asarray(camera[0])))
 if focus<=focal_mm/1000:p.error('focus distance must exceed the assumed focal length')
 scene['sensor'].update({'type':'thinlens','aperture_radius':focal_mm/(2*a.f_number*1000),'focus_distance':focus})
 print('thin_lens focal_mm',focal_mm,'f_number',a.f_number,'aperture_radius_m',focal_mm/(2*a.f_number*1000),'focus_m',focus,'sensor_width_mm',a.sensor_width_mm,'exposure not calibrated',flush=True)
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
warm*=a.desk_lm/(np.pi*extra['emitter_area']*683*np.trapezoid(warm*y,w))
warm_spec={'type':'regular','wavelength_min':380.,'wavelength_max':730.,'values':', '.join(str(float(z)) for z in warm)}
lamp_mesh,_=extra['lamp_emitter'];lamp={'type':'ply','filename':str(lamp_mesh),'bsdf':{'type':'diffuse','reflectance':{'type':'uniform','value':0.}}}
if a.lights in ('both','desk'):lamp['emitter']={'type':'area','radiance':warm_spec}
scene['desk_lamp_emitter']=lamp
print('light selection',a.lights,'desk assumed emitted flux lm',a.desk_lm,'luminous mesh area',extra['emitter_area'],flush=True)
# Four measured LED strips replace the former tube sources. Each strip has the
# tested luminous dimensions; backing is only an approximate enclosure.
import office_measured83_source as measured83
measured83.register()
if a.lights in ('both','ceiling'):measured83.add_lights(scene, mode=a.photometry_mode, mi=mi)
print('four tested LED strips; measured IES and SPD, approximate uniform emitting face and backing',flush=True)
preprocess_seconds=time.perf_counter()-preprocess_start;print('preprocess_seconds',preprocess_seconds,flush=True)
if a.prepare_only:
 (a.output/'profile.json').write_text(json.dumps({'preprocess_seconds':preprocess_seconds,'cache':a.geometry_cache,'cache_hit':cache_hit if a.geometry_cache else False},indent=2),encoding='utf8');sys.exit(0)
t=time.perf_counter();s=mi.load_dict(scene);measured83.prepare_scene(s);scene_setup_seconds=time.perf_counter()-t;print('scene_setup_seconds',scene_setup_seconds,flush=True)
if a.probe_samples:
 import office_measured83_probe
 office_measured83_probe.run(s,a.output,a.probe_samples,a.seed,a.depth,a.photometry_mode,a.probe_grid,a.lights)
pass_seconds=[]
for i in range(a.passes):
 seed=a.seed+i;t=time.perf_counter();img=np.asarray(mi.render(s,seed=seed,spp=a.spp));elapsed=time.perf_counter()-t;pass_seconds.append(elapsed);assert np.isfinite(img).all();print('seed',seed,'render_seconds',elapsed,'meanRGB',img.mean(axis=(0,1)),flush=True)
 out=a.output/('room_linear.npy' if a.passes==1 else f'pass-{seed}.npy');np.save(out,img)
 if a.debug_diffuse or a.debug_remainder:mi.Bitmap(np.asarray(img,dtype=np.float32)).write(str(out.with_suffix('.exr')))
 if a.passes==1:
  from eye import write_png,encode
  write_png(a.output/'preview.png',encode(np.maximum(img,0),1000.))
(a.output/'profile.json').write_text(json.dumps({'photometry_mode':a.photometry_mode,'four_strips':a.lights in ('both','ceiling'),'desk_light_disabled':a.lights=='ceiling','desk_assumed_emitted_lm':a.desk_lm,'display_exposure':1000.,'preprocess_seconds':preprocess_seconds,'scene_setup_seconds':scene_setup_seconds,'render_seconds':pass_seconds,'width':a.width,'height':a.height,'spp':a.spp,'sampler':a.sampler,'lights':a.lights,'emitter':a.emitter,'camera_model':a.camera_model,'f_number':a.f_number,'sensor_width_mm':a.sensor_width_mm,'focus_distance':focus if a.camera_model=='thinlens' else None,'focal_mm':focal_mm if a.camera_model=='thinlens' else None,'asset_pbr':a.asset_pbr,'debug_implementation':a.debug_implementation,'debug_diffuse':a.debug_diffuse,'debug_remainder':a.debug_remainder,'cc0_chair':a.cc0_chair,'cache':a.geometry_cache,'cache_hit':cache_hit if a.geometry_cache else False},indent=2),encoding='utf8')
print('saved',a.output,flush=True)
