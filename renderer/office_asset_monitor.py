"""Fetch CC0 monitor and replace one box monitor with textured geometry."""
from pathlib import Path
import hashlib,urllib.request
import numpy as np
URL='https://mint.gg/free-3d-models/download/desktop-computer-monitor.glb'
SHA='0e75757c18d34aaff96fdf02d3824a6563bfc5665bcbe6e71607a45e0eaabaae'
DATA=Path(__file__).resolve().parent/'local-data/mint-desktop-monitor.glb'
def get():
 DATA.parent.mkdir(exist_ok=True)
 if not DATA.exists():DATA.write_bytes(urllib.request.urlopen(urllib.request.Request(URL,headers={'User-Agent':'python-requests/2.32.3'}),timeout=90).read())
 assert hashlib.sha256(DATA.read_bytes()).hexdigest()==SHA,'asset checksum mismatch'
 return DATA
def prepare(meshdir):
 import trimesh
 src=trimesh.load(get(),force='scene').to_geometry();assert src.visual.kind=='texture'
 # One existing monitor and its stand, selected on their original room bounds.
 old=trimesh.load(meshdir/'monitors.ply',force='mesh');c=old.triangles_center
 remove=(c[:,0]>1.80)&(c[:,0]<2.45)&(c[:,1]>21.19)&(c[:,1]<21.42)&(c[:,2]>18.96)
 assert 25<=np.count_nonzero(remove)<=45
 kept=old.submesh([~remove],append=True,repair=False);kept.export(meshdir/'monitors.ply')
 xyz=src.vertices.copy();scale=.55/(xyz[:,0].max()-xyz[:,0].min());out=np.empty_like(xyz)
 out[:,0]=2.125+(xyz[:,0]-(xyz[:,0].max()+xyz[:,0].min())/2)*scale
 out[:,1]=21.30-xyz[:,2]*scale
 out[:,2]=18.965+(xyz[:,1]-xyz[:,1].min())*scale
 src.vertices=out;src.visual.uv[:,1]=1-src.visual.uv[:,1];src.export(meshdir/'cc0_monitor.ply');src.visual.material.baseColorTexture.convert('RGB').save(meshdir/'cc0_monitor_diffuse.png')
 print('CC0 monitor replaced_faces',int(remove.sum()),'triangles',len(src.faces),'bounds',src.bounds.tolist(),flush=True)
 return meshdir/'cc0_monitor.ply',meshdir/'cc0_monitor_diffuse.png'
if __name__=='__main__':print(get())
