"""CC0 desk, coffee table, second monitor, and a two-part desk lamp."""
from pathlib import Path
import hashlib,urllib.request
import numpy as np
import trimesh
HERE=Path(__file__).resolve().parent;ROOT=HERE/'local-data'
ASSETS={
 'metal_office_desk':('metal_office_desk_1k.gltf',{'metal_office_desk_1k.gltf':('https://dl.polyhaven.org/file/ph-assets/Models/gltf/1k/metal_office_desk/metal_office_desk_1k.gltf','723956efef6da35ad41494efa5c3b820'),'metal_office_desk.bin':('https://dl.polyhaven.org/file/ph-assets/Models/gltf/8k/metal_office_desk/metal_office_desk.bin','96f258b9a64d36ca011f44de23da7c65'),'textures/metal_office_desk_nor_gl_1k.jpg':('https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/metal_office_desk/metal_office_desk_nor_gl_1k.jpg','bcf6793df61d9b5f097f2b9518866c45'),'textures/metal_office_desk_diff_1k.jpg':('https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/metal_office_desk/metal_office_desk_diff_1k.jpg','6a27263c95811fa902ddea6476d610e9'),'textures/metal_office_desk_arm_1k.jpg':('https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/metal_office_desk/metal_office_desk_arm_1k.jpg','fb76b1e17f07592608d3f144fce4bfce')}),
 'modern_coffee_table_01':('modern_coffee_table_01_1k.gltf',{'modern_coffee_table_01_1k.gltf':('https://dl.polyhaven.org/file/ph-assets/Models/gltf/1k/modern_coffee_table_01/modern_coffee_table_01_1k.gltf','f1c079ab5bc307630258cf3b40910511'),'modern_coffee_table_01.bin':('https://dl.polyhaven.org/file/ph-assets/Models/gltf/8k/modern_coffee_table_01/modern_coffee_table_01.bin','6e8f65bff935af308eab9eff062f6daa'),'textures/modern_coffee_table_01_rough_1k.jpg':('https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/modern_coffee_table_01/modern_coffee_table_01_rough_1k.jpg','6ccbc448fa0e2bed32eac52511e84e2c'),'textures/modern_coffee_table_01_diff_1k.jpg':('https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/modern_coffee_table_01/modern_coffee_table_01_diff_1k.jpg','356014e027b59c21b3c99ac112e645f9'),'textures/modern_coffee_table_01_nor_gl_1k.jpg':('https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/modern_coffee_table_01/modern_coffee_table_01_nor_gl_1k.jpg','d263e6131abc518760d6771390bc5066')})}
LAMP_URL='https://mint.gg/free-3d-models/download/clamp-desk-lamp.glb';LAMP_SHA='6b312b1a36f9b94caf445af9c7d6c09b660d29ff8e11359af3506f4897941e42'
def download(url):return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'python-requests/2.32.3'}),timeout=90).read()
def fetch():
 for name,(main,files) in ASSETS.items():
  for file,(url,digest) in files.items():
   p=ROOT/name/file;p.parent.mkdir(parents=True,exist_ok=True)
   if not p.exists():p.write_bytes(download(url))
   assert hashlib.md5(p.read_bytes()).hexdigest()==digest, str(p)
 p=ROOT/'mint-clamp-lamp.glb'
 if not p.exists():p.write_bytes(download(LAMP_URL))
 assert hashlib.sha256(p.read_bytes()).hexdigest()==LAMP_SHA
 return p
def save(m,meshdir,name,texture=True):
 if texture:
  assert m.visual.kind=='texture';m.visual.uv[:,1]=1-m.visual.uv[:,1]
  m.visual.material.baseColorTexture.convert('RGB').save(meshdir/(name+'.png'))
 m.export(meshdir/(name+'.ply'))
 return meshdir/(name+'.ply'),meshdir/(name+'.png') if texture else None
def remesh_region(path,region):
 old=trimesh.load(path,force='mesh');c=old.triangles_center; mask=region(c);assert mask.sum()>0 and mask.sum()<len(mask);old.submesh([~mask],append=True,repair=False).export(path);return int(mask.sum())
def prepare(meshdir,lamp_facing="toward"):
 assert lamp_facing in ("toward","away")
 lamp=fetch();result={}
 # One tabletop and legs from the CAD desk; replace only this footprint.
 region=lambda c:(c[:,0]>2.70)&(c[:,0]<4.60)&(c[:,1]>20.93)&(c[:,1]<21.86)
 nd=remesh_region(meshdir/'desk.ply',region);nl=remesh_region(meshdir/'desk_legs.ply',region)
 d=trimesh.load(ROOT/'metal_office_desk/metal_office_desk_1k.gltf',force='scene').to_geometry();v=d.vertices.copy();o=np.empty_like(v)
 o[:,0]=3.655+v[:,0]*.90;o[:,1]=21.395-v[:,2]*.90;o[:,2]=18.225+v[:,1]*(.740/.7875);d.vertices=o
 result['desk']=save(d,meshdir,'cc0_office_desk');print('replaced desk faces',nd,nl,'bounds',d.bounds.tolist(),flush=True)
 # Add coffee table in the open strip in front of the sofa.
 t=trimesh.load(ROOT/'modern_coffee_table_01/modern_coffee_table_01_1k.gltf',force='scene').to_geometry();v=t.vertices.copy();o=np.empty_like(v)
 o[:,0]=3.60+v[:,2];o[:,1]=22.53+v[:,0];o[:,2]=18.225+v[:,1];t.vertices=o
 result['table']=save(t,meshdir,'cc0_coffee_table');print('table bounds',t.bounds.tolist(),flush=True)
 # Replace another monitor with the same source model at the adjacent station.
 region2=lambda c:(c[:,0]>1.26)&(c[:,0]<1.90)&(c[:,1]>21.64)&(c[:,1]<21.86)&(c[:,2]>18.96)
 removed=remesh_region(meshdir/'monitors.ply',region2)
 import office_asset_monitor
 m=trimesh.load(office_asset_monitor.get(),force='scene').to_geometry();v=m.vertices.copy();sc=.55/(v[:,0].max()-v[:,0].min());xx=(v[:,0]-(v[:,0].max()+v[:,0].min())/2)*sc;yy=-v[:,2]*sc;angle=np.deg2rad(9.);o=np.empty_like(v)
 o[:,0]=1.585+np.cos(angle)*xx-np.sin(angle)*yy;o[:,1]=21.745+np.sin(angle)*xx+np.cos(angle)*yy;o[:,2]=18.965+(v[:,1]-v[:,1].min())*sc;m.vertices=o
 result['monitor']=save(m,meshdir,'cc0_second_monitor');print('second monitor replaced',removed,'bounds',m.bounds.tolist(),flush=True)
 # Transform lamp housing and its separately authored luminous mesh together.
 scn=trimesh.load(lamp,force='scene');assert set(scn.geometry)=={'Box.001','Box.001_1'}
 for typ,key in [('lamp_body','Box.001'),('lamp_emitter','Box.001_1')]:
  z=scn.geometry[key].copy();v=z.vertices.copy();o=np.empty_like(v);sgn=-1 if lamp_facing=='toward' else 1;o[:,0]=4.28+sgn*v[:,0];o[:,1]=21.15-sgn*v[:,2];o[:,2]=18.965+(v[:,1]+.08799377);z.vertices=o
  result[typ]=save(z,meshdir,'cc0_'+typ,texture=(typ=='lamp_body'))
  if typ=='lamp_emitter':result['emitter_area']=float(z.area)
  print(typ,'facing',lamp_facing,'triangles',len(z.faces),'area',z.area,'bounds',z.bounds.tolist(),flush=True)
 return result
if __name__=='__main__':fetch();print('assets verified')
