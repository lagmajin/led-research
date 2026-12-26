"""Test whether the lamp housing hides emitter points from the office camera."""
from pathlib import Path
import numpy as np,trimesh
import office_realistic
import mitsuba as mi
mi.set_variant('cuda_ad_rgb');root=Path(__file__).resolve().parent;cam=np.array([5.5,19.4,19.75]);results=[]
for label,directory in [('away','output-mixed-ceiling-seed830'),('toward','output-mixed-front-ceiling')]:
 p=root/directory/'meshes';m=trimesh.load(p/'cc0_lamp_emitter.ply',force='mesh');rng=np.random.default_rng(987);i=rng.choice(len(m.faces),10000,p=m.area_faces/m.area);u=rng.random((len(i),2));q=np.sqrt(u[:,0]);bar=np.stack([1-q,q*(1-u[:,1]),q*u[:,1]],axis=1);pts=np.einsum('ij,ijk->ik',bar,m.triangles[i]);norm=m.face_normals[i]
 scene=mi.load_dict({'type':'scene','body':{'type':'ply','filename':str(p/'cc0_lamp_body.ply')}});diff=cam-pts;dist=np.linalg.norm(diff,axis=1);d=diff/dist[:,None];o=pts+d*1e-4;ray=mi.Ray3f(mi.Point3f(*[mi.Float(o[:,k]) for k in range(3)]),mi.Vector3f(*[mi.Float(d[:,k]) for k in range(3)]));ray.maxt=mi.Float(dist-2e-4);blocked=np.asarray(scene.ray_test(ray));cos=np.maximum(np.sum(norm*d,axis=1),0);fraction=float(np.sum(cos*(~blocked))/np.sum(cos));print(label,'visible_projected_fraction',f'{fraction:.9f}','samples',len(i));results.append(fraction)
assert results[0]<.01 and results[1]>.2
print('assert: passed; only occlusion by lamp housing, not room objects')
