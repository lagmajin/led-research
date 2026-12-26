"""Replace one CAD chair with a size-fitted CC0 office chair."""
from pathlib import Path
import hashlib,urllib.request
import numpy as np
import trimesh
URL='https://mint.gg/free-3d-models/download/office-desk-chair.glb';SHA='6e84b2a8843ccfb8ced0bde1d8af4535cbbf1ef511eb17dca00b3907863abfdd';DATA=Path(__file__).resolve().parent/'local-data/mint-office-desk-chair.glb'
def get():
 DATA.parent.mkdir(exist_ok=True)
 if not DATA.exists():DATA.write_bytes(urllib.request.urlopen(urllib.request.Request(URL,headers={'User-Agent':'python-requests/2.32.3'}),timeout=90).read())
 assert hashlib.sha256(DATA.read_bytes()).hexdigest()==SHA,'chair checksum mismatch'
 return DATA
def prepare(meshdir):
 old=trimesh.load(meshdir/'chairs.ply',force='mesh');c=old.triangles_center;remove=(c[:,0]>1.79)&(c[:,0]<2.43)&(c[:,1]>20.40)&(c[:,1]<21.00);n=int(remove.sum());assert 120<=n<=160;old.submesh([~remove],append=True,repair=False).export(meshdir/'chairs.ply')
 src=trimesh.load(get(),force='scene').to_geometry();assert src.visual.kind=='texture';xyz=src.vertices.copy();sc=.995/(xyz[:,1].max()-xyz[:,1].min());out=np.empty_like(xyz);out[:,0]=2.116-xyz[:,0]*sc;out[:,1]=20.72+xyz[:,2]*sc;out[:,2]=18.225+(xyz[:,1]-xyz[:,1].min())*sc;src.vertices=out;src.visual.uv[:,1]=1-src.visual.uv[:,1];src.export(meshdir/'cc0_chair.ply');src.visual.material.baseColorTexture.convert('RGB').save(meshdir/'cc0_chair_diffuse.png');print('CC0 chair replaced_faces',n,'triangles',len(src.faces),'bounds',src.bounds.tolist(),flush=True);return meshdir/'cc0_chair.ply',meshdir/'cc0_chair_diffuse.png'
if __name__=='__main__':print(get())
