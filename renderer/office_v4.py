"""Task 70 with isolated, initialization-corrected measured-BRDF plugin."""
from pathlib import Path
import argparse, os, sys, time
import numpy as np
try:
 import rhino3dm as rh
 import mitsuba as mi
except ImportError:
 import tempfile
 sys.path[:0]=[os.path.join(tempfile.gettempdir(),x) for x in ('rhino3dm-led-research','mitsuba-rgltest')]
 import rhino3dm as rh
 import mitsuba as mi
HERE=Path(__file__).resolve().parent
DATA=HERE/'local-data/task70'

def spectrum(file, scale=1):
 a=np.loadtxt(file,delimiter=',',skiprows=1)
 w=np.arange(380,731,5)
 return {'type':'regular','wavelength_min':380.,'wavelength_max':730., 'values':', '.join(str(float(v)) for v in (np.interp(w,a[:,0],a[:,1])*scale))}

def scene_meshes(out):
 f=rh.File3dm.Read(str(DATA/'t70_reference_office_lab518.3dm'))
 wanted={'ceiling':'ceiling','chairs':'chairs','couch':'couch','cupboard':'cupboard','desk_legs':'desk_legs','desks':'desk','door':'door','floor':'floor','interior_walls':'walls','monitors':'monitors','window_frame':'frame','luminaires':'emitter','glazing':'window'}
 groups={k:([],[]) for k in set(wanted.values())}
 for obj in f.Objects:
  layer=f.Layers[obj.Attributes.LayerIndex].Name
  if layer not in wanted: continue
  g=obj.Geometry
  try: meshes=[face.GetMesh(rh.MeshType.Render) for face in g.Faces] if isinstance(g,rh.Brep) else [g.GetMesh(rh.MeshType.Render)]
  except (AttributeError,RuntimeError): continue
  vs,fs=groups[wanted[layer]]
  for m in meshes:
   if m is None: continue
   base=len(vs); vs.extend([(p.X,p.Y,p.Z) for p in m.Vertices])
   for face in m.Faces:
    a,b,c,d=face
    fs.append((base+a,base+b,base+c))
    if c!=d: fs.append((base+a,base+c,base+d))
 out.mkdir(parents=True,exist_ok=True)
 for name,(v,fs) in groups.items():
  v=np.array(v,dtype=np.float32); fs=np.array(fs,dtype=np.int32)
  if name=='emitter':
   # Light sheets must face into room; orient by measured CAD vertex geometry.
   a,b,c=v[fs[:,0]],v[fs[:,1]],v[fs[:,2]]
   bad=np.cross(b-a,c-a)[:,2]>0
   fs[bad]=fs[bad][:,[0,2,1]]
  with (out/(name+'.ply')).open('w',encoding='ascii') as o:
   o.write(f'ply\nformat ascii 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(fs)}\nproperty list uchar int vertex_indices\nend_header\n')
   np.savetxt(o,v,fmt='%.8f'); np.savetxt(o,np.c_[np.full(len(fs),3),fs],fmt='%d')
  print(name,len(v),'vertices',len(fs),'triangles',flush=True)
 return groups

def main():
 p=argparse.ArgumentParser(); p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=1080);p.add_argument('--spp',type=int,default=512);p.add_argument('--depth',type=int,default=16);p.add_argument('--output',type=Path,default=HERE/'output-office-fixed');p.add_argument('--seed',type=int,default=42);p.add_argument('--camera',choices=['A','B'],default='A'); p.add_argument('--daylight-scale',type=float,default=.04); p.add_argument('--no-gloss',action='store_true'); p.add_argument('--sun-scale',type=float,default=.14); p.add_argument('--fixed-plugin-root',type=Path,required=True); args=p.parse_args()
 args.output.mkdir(parents=True,exist_ok=True); scene_meshes(args.output/'meshes')
 mi.set_variant('cuda_ad_spectral'); mi.file_resolver().prepend(str(args.fixed_plugin_root.resolve())); import office_light, office_directional_window; office_light.register(); office_directional_window.register(mi); print('mitsuba',mi.__version__,mi.variant(),flush=True)
 origin,target=(([5.5,19.4,19.75],[1.15,22.0,19.4]) if args.camera=='A' else ([5.5,23.1,19.75],[1.15,20.,19.35]))
 scene={'type':'scene','integrator':{'type':'path','max_depth':args.depth,'rr_depth':5},'sensor':{'type':'perspective','to_world':mi.ScalarTransform4f.look_at(origin=origin,target=target,up=[0,0,1]),'fov':65.,'sampler':{'type':'independent','sample_count':args.spp},'film':{'type':'hdrfilm','width':args.width,'height':args.height,'pixel_format':'rgb','rfilter':{'type':'box'}}}}
 for name in ['ceiling','chairs','couch','cupboard','desk_legs','desk','door','floor','walls','monitors','frame']:
  reflectance=spectrum(DATA/('T70_office_'+name+'.csv'),.9 if name in ('floor','desk') else 1.)
  material=({'type':'roughplastic','alpha':.15,'diffuse_reflectance':reflectance} if name in ('floor','desk') and not args.no_gloss else {'type':'diffuse','reflectance':reflectance})

  if name=='walls':
   import office_brdf
   bsdf=office_brdf.material();bsdf['material']['type']='measured_fixed'
  else: bsdf={'type':'twosided','material':material}
  scene[name]={'type':'ply','filename':str(args.output/'meshes'/ (name+'.ply')),'bsdf':bsdf}
 scene['emitter']={'type':'ply','filename':str(args.output/'meshes/emitter.ply'),'emitter':{'type':'office_measured_area','nested_emitter':{'type':'area','radiance':spectrum(DATA/'Fluorescent_840.csv')}}}
 scene.update(office_directional_window.scene_entries(mi,sky_scale=args.daylight_scale,sun_scale=args.sun_scale))
 print('Fixed measured BRDF plugin; measured LDT and RGL replacement wall; directional window approximation; sun_scale',args.sun_scale,flush=True)
 t=time.perf_counter();s=mi.load_dict(scene); office_light.prepare_scene(s); office_directional_window.prepare_scene(s); im=mi.render(s,seed=args.seed,spp=args.spp); img=np.array(im); print('render_seconds',time.perf_counter()-t,'mean',img.mean((0,1)),'max',img.max(),flush=True)
 assert np.isfinite(img).all();np.save(args.output/'room_linear.npy',img)
 from eye import write_png,encode
 write_png(args.output/'office_preview.png',encode(np.maximum(img,0),20.))
 print('saved',args.output.resolve(),flush=True)
if __name__=='__main__':main()
