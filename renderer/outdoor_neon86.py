"""Stylized outdoor neon sign. Relative Getty neon spectrum, assumed 1200 lm."""
from pathlib import Path
import sys,tempfile,time,json,argparse
sys.path.insert(0,tempfile.gettempdir()+'/mitsuba-rgltest')
import numpy as np, trimesh,mitsuba as mi
from eye import write_png,encode
p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=1080);p.add_argument('--spp',type=int,default=512);p.add_argument('--passes',type=int,default=1);p.add_argument('--seed',type=int,default=8601);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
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
scene={'type':'scene','integrator':{'type':'path','max_depth':16,'rr_depth':5},'sensor':{'type':'perspective','to_world':T.look_at(origin=[.0,-7.7,3.4],target=[-.05,0,1.55],up=[0,0,1]),'fov':65.,'sampler':{'type':'independent','sample_count':a.spp},'film':{'type':'hdrfilm','width':a.width,'height':a.height,'pixel_format':'rgb','rfilter':{'type':'gaussian','stddev':.6}}}}
def box(name,pos,half,rho,rough=.25):
 scene[name]={'type':'cube','to_world':T.translate(pos)@T.scale(half),'bsdf':{'type':'roughplastic','alpha':rough,'diffuse_reflectance':{'type':'uniform','value':rho}}}
box('facade',[0,.14,1.8],[4,.15,1.8],.25);box('signboard',[-.1,-.033,2.26],[2.05,.028,.78],.045)
box('door',[2.48,-.025,1.15],[.68,.03,1.15],.055);box('window',[-2.8,-.03,1.08],[.83,.035,.86],.045);box('frame_top',[0,-.06,3.22],[4,.04,.055],.1)
# Wet asphalt approximation: glossy dielectric lobe with diffuse substrate, not measured BRDF.
box('ground',[0,-3.8,-.05],[7,7,.05],.095,.075)
scene['neon']={'type':'ply','filename':str((a.output/'neon.ply').resolve()),'bsdf':{'type':'diffuse','reflectance':0.},'emitter':{'type':'area','radiance':spec}}
# Faint cool night fill, art-directed and not a measured sky.
scene['nightfill']={'type':'constant','radiance':{'type':'rgb','value':[.000015,.000025,.00005]}}
t0=time.perf_counter();s=mi.load_dict(scene);setup=time.perf_counter()-t0;times=[]
for i in range(a.passes):
 start=time.perf_counter();img=np.asarray(mi.render(s,seed=a.seed+i,spp=a.spp));times.append(time.perf_counter()-start);assert np.isfinite(img).all();np.save(a.output/f'pass-{a.seed+i}.npy',img);print('pass',i,'time',times[-1],'mean',img.mean((0,1)),flush=True)
 if a.passes==1:write_png(a.output/'preview.png',encode(np.maximum(img,0),1000.))
(a.output/'profile.json').write_text(json.dumps({'geometry':'authored polylines and simple cubes','spectrum':'Getty neon reference, relative only','assumed_total_neon_lm':target_flux,'emissive_area_m2':area,'sky':'assumed cool constant','width':a.width,'height':a.height,'spp':a.spp,'passes':a.passes,'seed':a.seed,'setup_s':setup,'render_s':times},indent=2),encoding='utf8')
