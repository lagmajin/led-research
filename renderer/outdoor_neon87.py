"""Outdoor neon sign with CC0 material maps and modeled wet asphalt."""
from pathlib import Path
import sys,tempfile,time,json,argparse
sys.path.insert(0,tempfile.gettempdir()+'/mitsuba-rgltest')
import numpy as np, trimesh,mitsuba as mi
from eye import write_png,encode
p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=1080);p.add_argument('--spp',type=int,default=512);p.add_argument('--passes',type=int,default=1);p.add_argument('--seed',type=int,default=8601);p.add_argument('--output',type=Path,required=True);p.add_argument('--no-puddles',action='store_true');p.add_argument('--no-neon',action='store_true');a=p.parse_args()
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
meshes=[]
for curve in polys:
 for s,e in zip(curve,curve[1:]):
  if np.linalg.norm(np.array(s)-np.array(e))<1e-8:continue
  meshes.append(trimesh.creation.cylinder(radius=.016,segment=[[s[0],-.072,s[1]],[e[0],-.072,e[1]]],sections=12))
tube=trimesh.util.concatenate(meshes);tube.export(a.output/'neon.ply');area=float(tube.area)
root=Path(__file__).resolve().parent;spd=np.loadtxt(root/'local-data/getty-neon-reference.csv',delimiter=',');cmf=np.loadtxt(root.parent/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',');w=np.arange(380.,731.);v=np.interp(w,spd[:,0],spd[:,1]);y=np.interp(w,cmf[:,0],cmf[:,2]);target_flux=1200.;v*=target_flux/(np.pi*area*683*np.trapezoid(v*y,w));assert np.isclose(np.pi*area*683*np.trapezoid(v*y,w),target_flux,rtol=1e-12);spec={'type':'regular','wavelength_min':380.,'wavelength_max':730.,'values':', '.join(map(str,v))}
scene={'type':'scene','integrator':{'type':'path','max_depth':16,'rr_depth':5},'sensor':{'type':'perspective','to_world':T.look_at(origin=[.35,-7.9,2.0],target=[-.05,0,0.95],up=[0,0,1]),'fov':72.,'sampler':{'type':'independent','sample_count':a.spp},'film':{'type':'hdrfilm','width':a.width,'height':a.height,'pixel_format':'rgb','rfilter':{'type':'gaussian','stddev':.6}}}}
# Texture RGB files are appearance data, not measured spectral reflectance.
texdir=root/'local-data/outdoor87'
def bitmap(name,raw=False,scale=(1.,1.)):
 return {'type':'bitmap','filename':str((texdir/name).resolve()),'raw':raw,'wrap_mode':'repeat','to_uv':mi.ScalarTransform3f.scale(scale)}
def box(name,pos,half,rho,rough=.25):
 scene[name]={'type':'cube','to_world':T.translate(pos)@T.scale(half),'bsdf':{'type':'roughplastic','alpha':rough,'diffuse_reflectance':{'type':'uniform','value':rho}}}
def material(asset,scale):
 return {'type':'normalmap','normalmap':bitmap(asset+'_nor_gl_2k.jpg',True,scale),'bsdf':{'type':'principled','roughness':bitmap(asset+'_rough_2k.jpg',True,scale),'base_color':bitmap(asset+'_diff_2k.jpg',False,scale),'metallic':0.0}}
scene['facade']={'type':'cube','to_world':T.translate([0,.14,1.8])@T.scale([4,.15,1.8]),'bsdf':material('brick_wall_02',(4.,2.))}
box('signboard',[-.1,-.041,2.26],[2.05,.025,.78],.035);box('sign_frame_top',[-.1,-.068,3.06],[2.12,.035,.045],.12,.12);box('sign_frame_left',[-2.22,-.068,2.27],[.05,.035,.82],.12,.12);box('sign_frame_right',[2.02,-.068,2.27],[.05,.035,.82],.12,.12)
box('roof',[0,-.055,3.54],[4.05,.12,.09],.12,.2);box('plinth',[0,-.04,.2],[4.0,.09,.2],.10,.3)
# Window recesses, slender mullions and doorway; warm interior illumination is assumed.
for i,x in enumerate((-2.96,2.82)):
 box(f'window_back{i}',[x,-.055,1.42],[.71,.018,.9],.035,.12)
 for j,xx in enumerate((x-.72,x,x+.72)):box(f'window_frame{i}_{j}',[xx,-.10,1.42],[.035,.05,.96],.09,.18)
 for j,zz in enumerate((.48,1.42,2.36)):box(f'window_rail{i}_{j}',[x,-.10,zz],[.74,.05,.035],.09,.18)
 # Faint diffuse warm card models interior emission; no actual light measurement.
 scene[f'interior{i}']={'type':'rectangle','to_world':T.translate([x,-.078,1.42])@T.rotate([1,0,0],90)@T.scale([.66,.85,1]),'bsdf':{'type':'diffuse','reflectance':0.0},'emitter':{'type':'area','radiance':{'type':'rgb','value':[.00016,.00009,.000045]}}}
 # A few shelves and objects provide shallow interior depth; their dimensions are authored.
 for k,z in enumerate((.95,1.50,2.02)):
  box(f'shelf{i}_{k}',[x,-.093,z],[.64,.012,.022],.06,.3)
 for k,(dx,z) in enumerate(((-.35,1.08),(.10,1.08),(.35,1.08),(-.25,1.64),(.25,1.64))):
  box(f'object{i}_{k}',[x+dx,-.097,z],[.055,.012,.11],.045,.28)
 # Ideal thin pane: zero thickness, no absorption; the result is not measured glazing.
 scene[f'window_glass{i}']={'type':'rectangle','to_world':T.translate([x,-.115,1.42])@T.rotate([1,0,0],90)@T.scale([.66,.85,1]),'bsdf':{'type':'thindielectric','int_ior':1.52,'ext_ior':1.0}}
# CC0 dry asphalt albedo+normal; roughness on damp road is an explicit visual assumption.
scene['ground']={'type':'cube','to_world':T.translate([0,-3.8,-.06])@T.scale([7,7,.06]),'bsdf':{'type':'normalmap','normalmap':bitmap('asphalt_02_nor_gl_2k.jpg',True,(4.,4.)),'bsdf':{'type':'roughplastic','alpha':.11,'diffuse_reflectance':bitmap('asphalt_02_diff_2k.jpg',False,(4.,4.))}}}
# Individually bounded patches approximate standing water; no wave or measured BRDF.
for i,(cx,cy,sx,sy,rz) in enumerate([] if a.no_puddles else [(-.10,-4.25,2.8,.85,4),(-2.7,-3.5,.8,.38,12),(2.7,-5.5,.8,.33,-12)]):
 theta=np.linspace(0,2*np.pi,128,endpoint=False);phase=i*1.71;radius=1+.09*np.sin(3*theta+phase)+.06*np.sin(7*theta+.4+phase)+.035*np.cos(11*theta-.6*phase)
 u=sx*radius*np.cos(theta);v=sy*radius*np.sin(theta);ang=np.deg2rad(rz);xyz=np.c_[cx+np.cos(ang)*u-np.sin(ang)*v,cy+np.sin(ang)*u+np.cos(ang)*v,np.full(len(theta),.003+i*.0001)]
 vertices=np.vstack(([cx,cy,.003+i*.0001],xyz));faces=np.array([[0,1+j,1+(j+1)%len(theta)] for j in range(len(theta))]);mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=False);file=a.output/f'puddle-{i}.ply';mesh.export(file)
 scene[f'puddle{i}']={'type':'ply','filename':str(file.resolve()),'bsdf':{'type':'roughplastic','alpha':.018,'diffuse_reflectance':{'type':'uniform','value':.025}}}
box('curb', [0,-.8,.065],[4.0,.18,.065],.20,.38)
scene['neon']={'type':'ply','filename':str((a.output/'neon.ply').resolve()),'bsdf':{'type':'diffuse','reflectance':0.}}
if not a.no_neon:scene['neon']['emitter']={'type':'area','radiance':spec}
# Faint cool night fill, art-directed and not a measured sky.
scene['nightfill']={'type':'envmap','filename':str((texdir/'cobblestone_street_night_2k.hdr').resolve()),'scale':0.0001,'to_world':T.rotate([0,0,1],90)}
t0=time.perf_counter();s=mi.load_dict(scene);setup=time.perf_counter()-t0;times=[]
for i in range(a.passes):
 start=time.perf_counter();img=np.asarray(mi.render(s,seed=a.seed+i,spp=a.spp));times.append(time.perf_counter()-start);assert np.isfinite(img).all();np.save(a.output/f'pass-{a.seed+i}.npy',img);print('pass',i,'time',times[-1],'mean',img.mean((0,1)),flush=True)
 if a.passes==1:write_png(a.output/'preview.png',encode(np.maximum(img,0),1000.))
(a.output/'profile.json').write_text(json.dumps({'geometry':'authored facade, window, puddle geometry' ,'materials':'Poly Haven CC0 brick_wall_02/asphalt_02 maps; wetness assumed','spectrum':'Getty neon reference, relative only','puddles_enabled':not a.no_puddles,'neon_enabled':not a.no_neon,'assumed_total_neon_lm':target_flux,'emissive_area_m2':area,'sky':'Poly Haven cobblestone_street_night HDRI scaled 0.0001 (art-directed, not calibrated)','width':a.width,'height':a.height,'spp':a.spp,'passes':a.passes,'seed':a.seed,'setup_s':setup,'render_s':times},indent=2),encoding='utf8')
