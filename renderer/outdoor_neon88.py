"""Outdoor neon sign with CC0 material maps and modeled wet asphalt."""
from pathlib import Path
import sys,tempfile,time,json,argparse
sys.path.insert(0,tempfile.gettempdir()+'/mitsuba-rgltest')
import numpy as np, trimesh,mitsuba as mi
from eye import write_png,encode
p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=1080);p.add_argument('--spp',type=int,default=512);p.add_argument('--passes',type=int,default=1);p.add_argument('--seed',type=int,default=8601);p.add_argument('--output',type=Path,required=True);p.add_argument('--no-puddles',action='store_true');p.add_argument('--no-neon',action='store_true');p.add_argument('--cafe',action='store_true');
p.add_argument('--counter',action='store_true')
p.add_argument('--bar',action='store_true')
p.add_argument('--cycles',type=float,default=1.)
for flag in ('artisan','straight','bright-ends','bottles'):
 p.add_argument('--'+flag,action='store_true')
p.add_argument('--batch',type=int,default=0)
p.add_argument('--bench',action='store_true')
p.add_argument('--lens',action='store_true')
p.add_argument('--opal', action='store_true')
p.add_argument('--guide93',action='store_true',help='Train and compare the counter proposal')
p.add_argument('--cached93',action='store_true',help='Use the fitted counter light distribution')
p.add_argument('--spatial94',choices=['train','bench','render'])
p.add_argument('--panels94',action='store_true')
p.add_argument('--globe95',choices=['prepare','full','lut','neural','corrected'])
p.add_argument('--phase95',type=int,choices=range(4))
p.add_argument('--globe96',choices=['full','lut','neural','corrected'])
p.add_argument('--fixture96',nargs=10,type=float,help='ellipse count width height depth z spacing thickness S K (mm units)')
p.add_argument('--globe97',choices=['full','lut','neural','corrected'])
p.add_argument('--globe98',choices=['full','lut','neural','corrected'])
p.add_argument('--mix98',action='store_true')
p.add_argument('--sodium108',choices=['sodium','white'])
p.add_argument('--sodium109',action='store_true')
p.add_argument('--puddle109',action='store_true')
p.add_argument('--mix110',choices=['environment','mixed'])
p.add_argument('--probe110',action='store_true')
p.add_argument('--spectral110',action='store_true')
p.add_argument('--component112',choices=['all','sodium','led','environment'])
p.add_argument('--depth112',type=int,choices=[1,2,16],default=16)
p.add_argument('--health110',choices=['fresh','clean200a','dirty200a'],default='fresh')
p.add_argument('--sox110',choices=['new','nominal5000'],default='new')
p.add_argument('--sampling110',choices=['baseline','focused','balanced','broad'],default='baseline')
p.add_argument('--glass104',action='store_true')
p.add_argument('--close104',action='store_true')
p.add_argument('--wood104',action='store_true')
p.add_argument('--probe103',action='store_true')
p.add_argument('--glint103',action='store_true')
p.add_argument('--shelf100',choices=['fold','focus','independent'],help='Angled shelf diffusers, optionally add 4 stratified (focus) or independent spp per 4 base spp on the shelf')
p.add_argument('--control100', action='store_true')
p.add_argument('--study100',action='store_true')
p.add_argument('--proposal99',action='store_true')
p.add_argument('--probe99',action='store_true')
p.add_argument('--wide99',action='store_true')
p.add_argument('--design98',action='store_true')
a=p.parse_args()
if (a.mix98 or a.design98) and not a.globe98:p.error('requires --globe98')
if (a.sodium109 or a.puddle109 or a.mix110) and a.sodium108!='sodium':p.error('109/110 requires --sodium108 sodium')
if (a.sampling110!='baseline' or a.probe110) and not a.mix110:p.error('sampling110/probe110 requires --mix110')
if a.mix110 and a.sodium109:p.error('mix110 uses sampling110')
if a.spectral110 and (not a.mix110 or a.sampling110!='baseline' or a.sodium109):p.error('spectral110 requires mix110 and baseline sampling; specfilm has its own wavelength proposal')
if a.component112 and (not a.spectral110 or a.mix110!='mixed'):p.error('component112 requires spectral110 mixed scene')
if a.depth112!=16 and not a.component112:p.error('depth112 requires component112')
if (a.health110!='fresh' or a.sox110!='new') and a.mix110!='mixed':p.error('health110 and sox110 require --mix110 mixed')
if a.sodium108:a.no_neon=True
if a.globe98:
 if a.globe97 or a.fixture96:p.error('98 uses the calibrated spectral preset')
 a.globe97=a.globe98
if a.globe97:
 if a.globe96:p.error('choose one globe version')
 a.globe96=a.globe97
if a.globe96 and a.globe95:p.error('choose one globe model')
if a.fixture96 and not a.globe96:p.error('--fixture96 requires --globe96')
if a.globe96:
 from model96 import shop,validate
 q96=validate(a.fixture96 if a.fixture96 else shop)
 a.globe95=a.globe96
if a.globe95:
 a.panels94=True
 if a.phase95 is None:a.phase95=int(np.random.default_rng().integers(4)) if a.globe95=="corrected" else 0
if a.panels94:
 if a.spatial94 or a.guide93:p.error('keep light selection comparisons on original fixture')
 a.opal=True
if a.spectral110 and not a.batch:a.batch=32 if a.spp%32==0 else a.spp
if a.batch and (a.batch<0 or a.spp%a.batch):p.error('batch must divide spp')

if a.opal:a.artisan=True
if a.artisan:
 if a.cycles!=1.:p.error('--cycles is for the separate moving-striation experiment')
 a.bar=True
elif a.straight or a.bright_ends or a.bottles:
 p.error('--straight, --bright-ends and --bottles require --artisan')
if a.cycles<0 or not np.isfinite(a.cycles):p.error('invalid cycles')

if min(a.width,a.height,a.spp,a.passes)<1:p.error('invalid settings')
a.output.mkdir(parents=True,exist_ok=False);mi.set_variant('cuda_ad_spectral');T=mi.ScalarTransform4f
# The polyline font and physical dimensions are authored; no measured sign geometry.
polys=[]
def path(points):polys.append(points)
# Tube in x-z plane, mounted just in front of the storefront.
t=np.linspace(0,2*np.pi,25);path([(-1.55+.34*np.cos(v),2.25+.52*np.sin(v)) for v in t])
path([(-.91,1.73),(-.91,2.77),(-.52,2.77),(-.39,2.66),(-.39,2.43),(-.52,2.31),(-.91,2.31)])
path([(-.14,2.77),(-.14,1.73),(.40,1.73)]);path([(-.14,2.25),(.30,2.25)]);path([(-.14,2.77),(.40,2.77)])
path([(.68,1.73),(.68,2.77),(1.30,1.73),(1.30,2.77)])
for r in (.22,.285):
 arc=[]
 for x,z,start in [(1.63,2.74,0),(-2.21,2.74,90),(-2.21,1.76,180),(1.63,1.76,270)]:
  arc.extend((x+r*np.cos(t),z+r*np.sin(t)) for t in np.deg2rad(np.linspace(start,start+90,10)))
 path(arc+[arc[0]])
polys=[[(.82*(x+.29),3.07+.82*(z-2.25)) for x,z in line] for line in polys]
meshes=[]
for curve in polys:
 for s,e in zip(curve,curve[1:]):
  if np.linalg.norm(np.array(s)-np.array(e))<1e-8:continue
  meshes.append(trimesh.creation.cylinder(radius=.016,segment=[[s[0],-.23,s[1]],[e[0],-.23,e[1]]],sections=12))
tube=trimesh.util.concatenate(meshes);tube.export(a.output/'neon.ply');area=float(tube.area)
root=Path(__file__).resolve().parent;spd=np.loadtxt(root/'local-data/getty-neon-reference.csv',delimiter=',');cmf=np.loadtxt(root.parent/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',');w=np.arange(380.,731.);v=np.interp(w,spd[:,0],spd[:,1]);y=np.interp(w,cmf[:,0],cmf[:,2]);target_flux=4400.;v*=target_flux/(np.pi*area*683*np.trapezoid(v*y,w));assert np.isclose(np.pi*area*683*np.trapezoid(v*y,w),target_flux,rtol=1e-12);spec={'type':'regular','wavelength_min':380.,'wavelength_max':730.,'values':', '.join(map(str,v))}
scene={'type':'scene','integrator':{'type':'path','max_depth':16,'rr_depth':5},'sensor':{'type':'perspective','to_world':T.look_at(origin=[3.6,-10.6,2.65],target=[0,0,.22],up=[0,0,1]),'fov':69.,'sampler':{'type':'independent','sample_count':a.spp},'film':{'type':'hdrfilm','width':a.width,'height':a.height,'pixel_format':'rgb','rfilter':{'type':'gaussian','stddev':.6}}}}
# Texture RGB files are appearance data, not measured spectral reflectance.
texdir=root/'local-data/outdoor87'
def bitmap(name,raw=False,scale=(1.,1.)):
 return {'type':'bitmap','filename':str((texdir/name).resolve()),'raw':raw,'wrap_mode':'repeat','to_uv':mi.ScalarTransform3f.scale(scale)}
def box(name,pos,half,rho,rough=.25):
 scene[name]={'type':'cube','to_world':T.translate(pos)@T.scale(half),'bsdf':{'type':'roughplastic','alpha':rough,'diffuse_reflectance':{'type':'uniform','value':rho}}}
def material(asset,scale):
 return {'type':'normalmap','normalmap':bitmap(asset+'_nor_gl_2k.jpg',True,scale),'bsdf':{'type':'principled','roughness':bitmap(asset+'_rough_2k.jpg',True,scale),'base_color':bitmap(asset+'_diff_2k.jpg',False,scale),'metallic':0.0}}

rng=np.random.default_rng(88)
scene['facade']={'type':'rectangle','to_world':T.translate([0,0,4])@T.rotate([1,0,0],90)@T.scale([13,4,1]),'bsdf':material('brick_wall_02',(12.,4.))}
box('sign',[0,-.075,3.07],[2.2,.07,.765],.038,.35)
for j,z in enumerate([2.30,3.84,4.03]):
 box(f'ledge{j}',[0,-.16,z],[12,.18,.037],.12,.21)
for i,x in enumerate(np.arange(-9,10,2)):
 for z in (1.23,5.45):
  key=f'bay{i}_{int(z)}'
  box(key,[x,-.04,z],[.925,.035,1.04],.018)
  if (z<2 and abs(x)<=3) or (z>2 and i%3==0):
   power=rng.uniform(.00009,.00044)
   scene[key+'lit']={'type':'rectangle','to_world':T.translate([x,-.079,z])@T.rotate([1,0,0],90)@T.scale([.87,.97,1]),'emitter':{'type':'area','radiance':{'type':'rgb','value':[power,power*.52,power*.19]}}}
  for j,d in enumerate([-.91,0,.91]):
   box(key+f'post{j}',[x+d,-.215,z],[.025,.044,1.03],.042,.16)
  for j,h in enumerate([-.99,.61,.99]):
   box(key+f'rail{j}',[x,-.215,z+h],[.93,.05,.026],.05)
  scene[key+'glass']={'type':'rectangle','to_world':T.translate([x,-.19,z])@T.rotate([1,0,0],90)@T.scale([.89,.98,1]),'bsdf':{'type':'thindielectric','int_ior':1.52,'ext_ior':1.0}}
  if z>2:continue
  if abs(x)>3:
   for j in range(26):box(key+f'slat{j}',[x,-.28,.24+j*.078],[.91,.025,.036],.085,.32)
   continue
  if x==1:
   for j,d in enumerate([-.105,.105]):box(key+f'handle{j}',[x+d,-.29,1.1],[.014,.023,.28],.45,.09)
   continue
  for k,h in enumerate([.55,.98,1.41]):
   box(key+f'shelf{k}',[x,-.135,h],[.88,.05,.021],.05)
   for n in range(20):
    ht=rng.uniform(.08,.18)
    if rng.random()<.3:continue
    box(key+f'item{k}_{n}',[x-.79+n*.082,-.13,h+ht],[.037,.042,ht],rng.uniform(.02,.32))
for i,x in enumerate([-6,-4,4,6]):
 scene[f'drain{i}']={'type':'cylinder','p0':[x,-.32,0],'p1':[x,-.32,7],'radius':.062,'bsdf':{'type':'roughconductor','material':'Al','alpha':.29}}
 for j,z in enumerate([.3,1.95,3.64]):box(f'clip{i}_{j}',[x,-.32,z],[.072,.07,.023],.09)
for j in range(26):
 box(f'paver{j}',[j-12,-.68,.054],[.498,.68,.054],rng.uniform(.12,.21),.37)
 box(f'curb{j}',[j-12,-1.45,.063],[.496,.088,.063],rng.uniform(.18,.29),.37)
# CC0 dry asphalt albedo+normal; roughness on damp road is an explicit visual assumption.
scene['ground']={'type':'cube','to_world':T.translate([0,-3.8,-.06])@T.scale([7,7,.06]),'bsdf':{'type':'normalmap','normalmap':bitmap('asphalt_02_nor_gl_2k.jpg',True,(4.,4.)),'bsdf':{'type':'roughplastic','alpha':.11,'diffuse_reflectance':bitmap('asphalt_02_diff_2k.jpg',False,(4.,4.))}}}

if not a.no_puddles:
 from scipy.ndimage import gaussian_filter
 y,x=np.mgrid[-7:-1.57:.012,-7:7:.012]
 def field(sigma):
  f=gaussian_filter(rng.normal(size=x.shape),sigma)
  return f/f.std()
 shore=1-((x-1.9)/4.2)**2-((y+5.75)/1.45)**2+.32*field(19)+.095*field(4)+.043*field(1)
 h=.003+.00036*field(6)+.000095*field(1.6)
 for cx,cy in [(1,-5.6),(1.6,-5.95),(2.4,-5.3)]:
  d=np.hypot(x-cx,y-cy)
  h+=.00065*np.cos(94*d)*np.exp(-((d-.24)/.13)**2)
 idx=np.arange(x.size).reshape(x.shape)[:-1,:-1].ravel()
 n=x.shape[1]
 faces=np.vstack([np.c_[idx,idx+1,idx+n],np.c_[idx+1,idx+1+n,idx+n]])
 faces=faces[shore.ravel()[faces].min(1)>0]
 mesh=trimesh.Trimesh(np.c_[x.ravel(),y.ravel(),h.ravel()],faces,process=False)
 mesh.remove_unreferenced_vertices()
 file=a.output/'water.ply'
 mesh.export(file,vertex_normal=True)
 scene['water']={'type':'ply','filename':str(file.resolve()),'bsdf':{'type':'dielectric','int_ior':1.333,'ext_ior':1.0}}
scene['neon']={'type':'ply','filename':str((a.output/'neon.ply').resolve()),'bsdf':{'type':'diffuse','reflectance':0.}}
if not a.no_neon:scene['neon']['emitter']={'type':'area','radiance':spec}
# Faint cool night fill, art-directed and not a measured sky.
scene['nightfill']={'type':'envmap','filename':str((texdir/'cobblestone_street_night_2k.hdr').resolve()),'scale':0.000034,'to_world':T.rotate([0,0,1],90)}
if a.cafe or a.bar:
 from shop89 import build
 build(scene,a.output,T,box,material,glass=a.bar,filled=a.artisan)
if a.bar:
 from shop90 import details,discharge
 details(scene,a.output,T,material)
 if a.artisan:
  from shop91 import neon,lighting,relief
  lighting(scene,root)
  relief(scene,root,a.output)
  scene['integrator']['type']='volpath'
  area=neon(scene,a.output,polys,v*area,not a.straight,not a.bright_ends)
 else:area=discharge(scene,a.output,polys,v*area,a.cycles)
if a.counter:
 scene['sensor']['to_world']=T.look_at(origin=[.34,.07,1.39],target=[-1.98,2.58,1.12],up=[0,0,1])
 scene['sensor']['fov']=74.
if a.bottles:
 scene['sensor']['to_world']=T.look_at(origin=[-2.22,2.48,1.43],target=[-2.99,3.49,1.292],up=[0,0,1])
 scene['sensor']['fov']=40.
if a.control100: a.study100=True
if (a.shelf100 or a.study100 or a.proposal99 or a.wide99 or a.probe99) and not (a.design98 and a.counter and not a.cached93 and not a.mix98 and not a.guide93 and not a.spatial94):p.error('99/100 requires --design98 --counter without other guides or mix')
if a.design98:
 from design98 import fixtures
 fixtures(scene,T,box,wide=a.wide99)
if a.opal:
 from opal92 import apply
 panels=a.panels94
 if a.globe97:panels=(a.globe97,a.phase95,a.output,q96,98 if a.globe98 else 97)
 elif a.globe96:panels=(a.globe96,a.phase95,a.output,q96)
 elif a.globe95:panels=(a.globe95,a.phase95,a.output)
 apply(scene,T,a.output,panels=panels)
 if a.globe98:
  from placement98 import apply as arrange98
  arrange98(scene,T)
if a.lens:
 # 36 mm sensor width, focal length derived from the horizontal field of view.
 radius=.036/(2*np.tan(np.radians(scene['sensor']['fov'])/2))/(2*2.8)
 scene['sensor'].update(type='thinlens',aperture_radius=float(radius),focus_distance=1.8)
if (a.guide93 or a.cached93 or a.spatial94) and (not a.opal or not a.counter or a.bottles or a.no_neon or a.lens):
 p.error('light selection requires --opal --counter with the default camera and lights')
if a.mix98:
 from lightmix98 import run
 run(mi,scene,a)
 sys.exit(0)
if a.spatial94:
 from spatial94 import run
 run(mi,scene,a)
 sys.exit(0)
if a.guide93:
 from guide93 import run
 run(mi,scene,a)
 sys.exit(0)
if a.shelf100:
 if a.study100 or a.wide99 or a.lens or a.bottles or a.bench or (a.width,a.height)!=(1920,1080):p.error('shelf100 requires standard FHD counter')
 from reflect100 import fold,crop_sensor,fixed
 fold(scene,T)
 a.proposal99=True
 if a.shelf100 in ('focus','independent'):
  if a.batch not in (0,4) or a.spp<=0 or a.spp%4 or a.spp*a.passes>=4000000:p.error('focus uses 4 spp batches, fewer than 4M base samples')
  a.batch=4
  shelf_crop=crop_sensor(mi,scene,"independent" if a.shelf100=="independent" else "stratified")
if a.close104 or a.wood104 or a.glass104:
 if not a.shelf100 or a.glint103:p.error('104 requires --shelf100 without --glint103')
 if a.close104:
  scene['sensor']['to_world']=T.look_at(origin=[-1.48,3.80,1.50],target=[-1.62,4.70,1.515],up=[0,0,1])
  scene['sensor']['fov']=47.
 if a.glass104:
  from facet103 import apply as facets104
  facets104(scene,glass_only=True)
 if a.wood104:
  from wood104 import apply as finish104
  finish104(scene)
if a.glint103:
 if not a.shelf100:p.error('glint103 requires --shelf100')
 from facet103 import apply as facets103
 facets103(scene)
if a.study100:
 if a.wide99 or a.lens or a.probe99 or a.bottles or (a.width,a.height)!=(1920,1080):p.error('100 requires standard FHD counter')
 from reflect100 import run
 run(mi,scene,a,T)
 sys.exit(0)
if a.sodium108:
 import sodium108
 sodium108.register(mi)
 sodium108.apply(scene,mi,T,a.sodium108)
 if a.mix110:
  import mixture110
  mixture110.apply(scene,a.mix110,a.health110,a.sox110)
 if a.component112:
  import spectral112
  spectral112.apply(scene,a.component112,a.depth112)
 if a.spectral110:
  import spectral110
  band_metadata=spectral110.configure(scene)
 if a.mix110 and a.sampling110!='baseline':
  import sodium109_sensor
  sodium109_sensor.register(mi,base_mix={'focused':.25,'balanced':.5,'broad':.75}[a.sampling110])
  sodium109_sensor.wrap_sensor(scene)
 if a.sodium109:
  import sodium109_sensor
  sodium109_sensor.register(mi)
  sodium109_sensor.wrap_sensor(scene)
t0=time.perf_counter();s=mi.load_dict(scene);setup=time.perf_counter()-t0;times=[]
if a.sodium108:sodium108.prepare(s)
if a.spectral110:spectral110.metadata(s,band_metadata,a.output)
if a.probe110:
 mixture110.probe(s,a.output,a.width,a.height)
 sys.exit(0)
if a.puddle109:
 import sodium109_sensor
 sodium109_sensor.puddle_mask(s,a.output,a.width,a.height)
 sys.exit(0)
if a.probe103:
 from facet103 import diagnostic
 diagnostic(s,a.output)
 sys.exit(0)
if a.cached93:
 from guide93 import cached
 cached(mi,s,a.output)
if a.probe99:
 from glints99 import probe
 probe(mi,s,a.output)
 sys.exit(0)
if a.proposal99:
 from proposal99 import apply as guide99
 guide99(mi,s,a.output)
from batch92 import render,benchmark
if a.globe95 and a.globe95!='prepare' and sys.platform=='win32':
 from vram95 import monitor
 import threading
 usage=monitor()
 samples95=[]
 stop95=threading.Event()
 def poll95():
  while not stop95.is_set():
   samples95.append(usage())
   stop95.wait(.01)
 thread95=threading.Thread(target=poll95,daemon=True)
 thread95.start()

if a.bench:
 benchmark(mi,s,a)
 sys.exit(0)
for i in range(a.passes):
 start=time.perf_counter()
 img=spectral110.render(mi,s,a,i) if a.spectral110 else (fixed(mi,s,a,i,shelf_crop) if a.shelf100 in ("focus","independent") else render(mi,s,a,i))
 times.append(time.perf_counter()-start)
 assert np.isfinite(img).all()
 np.save(a.output/f'pass-{a.seed+i}.npy',img)
 print('pass',i,'time',times[-1],'mean',img.mean((0,1)),flush=True)
 if a.passes==1 and not a.spectral110:write_png(a.output/'preview.png',encode(np.maximum(img,0),1000.))
(a.output/'profile.json').write_text(json.dumps({'shelf100':a.shelf100,'batch':a.batch,'lens':a.lens,'opal':a.opal,'artisan':a.artisan,'straight':a.straight,'bright_ends':a.bright_ends,'bottles':a.bottles,'counter':a.counter,'bar':a.bar,'cycles':a.cycles,'cafe':a.cafe or a.bar,'geometry':'authored facade, window, puddle geometry' ,'materials':'Poly Haven CC0 brick_wall_02/asphalt_02 maps; wetness assumed','spectrum':'Getty neon reference, relative only','puddles_enabled':not a.no_puddles,'neon_enabled':not a.no_neon,'assumed_total_neon_lm':target_flux,'emissive_area_m2':area,'sky':'Poly Haven cobblestone_street_night HDRI scaled 0.000034 (art-directed, not calibrated)','width':a.width,'height':a.height,'spp':a.spp,'passes':a.passes,'seed':a.seed,'setup_s':setup,'render_s':times},indent=2),encoding='utf8')

if 'thread95' in globals():
 stop95.set()
 thread95.join()
 (a.output/'memory95.json').write_text(json.dumps(dict(peak=max(samples95),count=len(samples95))))

if a.sodium108:
 (a.output/'profile.json').write_text(json.dumps({
  'mode':a.sodium108,'spectral_importance':bool(a.spectral110 or a.sodium109 or a.sampling110!='baseline'),'spectral_sampling':('specfilm_srf_mixture' if a.spectral110 else 'latent_mixture' if a.sodium109 or a.sampling110!='baseline' else 'hdrfilm_default'),'mix110':a.mix110,'sampling110':a.sampling110,'spectral110':a.spectral110,'component112':a.component112,'depth112':a.depth112,'health110':a.health110,'sox110':a.sox110,'spectrum':('night environment only' if a.mix110=='environment' else 'LICA LPS and AcuVivid measured spectra' if a.mix110=='mixed' else 'LICA LPS measured' if a.sodium108=='sodium' else 'AcuVivid measured'),
  'luminaire':'Chalmit GR 100, approximate geometry',
  'photometry':'one approximate polar section, rotational symmetry assumed, normalized to 70 percent of assumed 12250 lm',
  'source_data_and_luminaire_same_sample':False,'street_height_m':5.8,
  'nightfill':('Poly Haven HDR scaled 0.00015; assumed' if a.mix110 else 'Poly Haven HDR scaled 0.000006; assumed'),
  'width':a.width,'height':a.height,'spp':a.spp,'passes':a.passes,'seed':a.seed,'setup_s':setup,'render_s':times},indent=2),encoding='utf8')
