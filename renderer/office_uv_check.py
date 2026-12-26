"""Check glTF-to-trimesh-to-Mitsuba UV convention for both downloaded assets."""
from pathlib import Path
import json,struct,tempfile
import numpy as np
import trimesh
from PIL import Image
import office_realistic
import mitsuba as mi
root=Path(__file__).resolve().parent/'local-data'
for name in ('mint-white-sofa.glb','mint-desktop-monitor.glb'):
 data=(root/name).read_bytes();size,_=struct.unpack_from('<II',data,12);j=json.loads(data[20:20+size]);start=20+size;_,kind=struct.unpack_from('<II',data,start);assert kind==0x004e4942;rawbin=memoryview(data)[start+8:]
 prim=j['meshes'][0]['primitives'][0];acc=j['accessors'][prim['attributes']['TEXCOORD_0']];view=j['bufferViews'][acc['bufferView']];assert acc['type']=='VEC2' and acc['componentType']==5126 and 'byteStride' not in view
 raw=np.frombuffer(rawbin[view.get('byteOffset',0)+acc.get('byteOffset',0):],dtype='<f4',count=acc['count']*2).reshape(-1,2).astype(float)
 mesh=trimesh.load(root/name,force='scene').to_geometry();uv=mesh.visual.uv.copy();assert uv.shape==raw.shape
 before=float(np.max(np.abs(uv-raw)));uv[:,1]=1-uv[:,1];after=float(np.max(np.abs(uv-raw)));print(name,'vertices',len(raw),'before_max_difference',f'{before:.9f}','after_max_difference',f'{after:.9f}');assert after<1e-7
mi.set_variant('scalar_rgb')
with tempfile.TemporaryDirectory() as d:
 image=np.array([[[255,0,0],[0,255,0]],[[0,0,255],[255,255,255]]],dtype=np.uint8);p=Path(d)/'uv.png';Image.fromarray(image).save(p)
 tex=mi.load_dict({'type':'bitmap','filename':str(p),'raw':True,'filter_type':'nearest'});si=mi.SurfaceInteraction3f();si.uv=mi.Point2f(.25,.25);rgb=np.asarray(tex.eval_3(si));print('mitsuba_uv_025_025_rgb',*rgb);assert np.allclose(rgb,[1,0,0])
print('assert: passed; orientation check does not validate all material channels')
