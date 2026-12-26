"""Fetch a CC0 sofa and fit it to the reference office's sofa footprint."""
from pathlib import Path
import hashlib,urllib.request
import numpy as np
URL='https://mint.gg/free-3d-models/download/white-modern-sofa.glb'
SHA='ccf14da14dc85ded1b6a99b928af847f48d8808121a4f12ab922bdaef529720f'
DATA=Path(__file__).resolve().parent/'local-data/mint-white-sofa.glb'
def get():
 DATA.parent.mkdir(exist_ok=True)
 if not DATA.exists(): DATA.write_bytes(urllib.request.urlopen(urllib.request.Request(URL,headers={'User-Agent':'python-requests/2.32.3'}),timeout=90).read())
 assert hashlib.sha256(DATA.read_bytes()).hexdigest()==SHA,'asset checksum mismatch'
 return DATA
def prepare(meshdir):
 import trimesh
 src=trimesh.load(get(),force='scene').to_geometry();assert src.visual.kind=='texture'
 old=trimesh.load(meshdir/'couch.ply',force='mesh');bounds=old.bounds.copy();xyz=src.vertices.copy();scale=(bounds[1,0]-bounds[0,0])/(xyz[:,0].max()-xyz[:,0].min());v=np.empty_like(xyz)
 v[:,0]=bounds[:,0].mean()+(xyz[:,0]-(xyz[:,0].max()+xyz[:,0].min())/2)*scale
 v[:,1]=bounds[:,1].mean()-xyz[:,2]*scale
 v[:,2]=bounds[0,2]+(xyz[:,1]-xyz[:,1].min())*scale
 src.vertices=v;src.visual.uv[:,1]=1-src.visual.uv[:,1];src.export(meshdir/'cc0_sofa.ply');src.visual.material.baseColorTexture.convert('RGB').save(meshdir/'cc0_sofa_diffuse.png')
 print('CC0 sofa triangles',len(src.faces),'bounds',src.bounds.tolist(),'original_bounds',bounds.tolist(),flush=True)
 return meshdir/'cc0_sofa.ply',meshdir/'cc0_sofa_diffuse.png'
if __name__=='__main__':print(get())
