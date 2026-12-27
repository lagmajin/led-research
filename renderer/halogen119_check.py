"""GPU geometry, no-glass regression and reproducible RNG smoke checks."""
from pathlib import Path
import numpy as np
import office_realistic
import mitsuba as mi
import drjit as dr
import halogen117_trace as src
import halogen118_trace as old
import halogen119_trace as new
import halogen119_pcg as pcg
import halogen119_geometry as geo

mi.set_variant('cuda_ad_spectral');folder=Path('renderer/output119-check')
test_rng=mi.PCG32(size=32,initstate=mi.UInt64(11901),initseq=mi.UInt64(dr.arange(mi.UInt32,32))+mi.UInt64(11901+0x9e3779b9))
assert len(np.unique(np.asarray(test_rng.next_float32())))==32
scene,mirror,capsule=new.build_scene(folder,24,5.,.0065,False,True)
shell_scene=mi.load_dict({'type':'scene','capsule':{'type':'ply','filename':str((folder/'capsule.ply').resolve()),'bsdf':{'type':'dielectric','int_ior':1.46,'ext_ior':1.0}}})
ray=mi.Ray3f(mi.Point3f(0,0,.0275),mi.Vector3f(1,0,0));a=shell_scene.ray_intersect(ray)
assert a.is_valid() and float(a.n.x[0])<0
ray2=mi.Ray3f(a.p+mi.Vector3f(1e-6,0,0),mi.Vector3f(1,0,0));b=shell_scene.ray_intersect(ray2)
assert b.is_valid() and float(b.n.x[0])>0
print('shell inner distance',float(a.t[0]),'outer distance',float(b.t[0]))
scene0,mirror0,_=new.build_scene(folder/'bare',24,5.,.0065,False,False)
pos,direction=src.sample_rays(10000,11901,5.)
x=old.trace_chunk(scene0,mirror0,pos,direction);y=new.trace_chunk(scene0,mirror0,None,pos,direction,max_events=32)
assert np.array_equal(x[0],y[0]) and np.array_equal(x[1],y[1]) and x[2]==y[3] and np.all(y[2]==0)
print('bare 10000 rays: old/new directions, reflection counts and remaining bit-identical')
try:
 one=pcg.trace_chunk(scene,mirror,capsule,pos,direction,11901,64);two=pcg.trace_chunk(scene,mirror,capsule,pos,direction,11901,64)
 assert all(np.array_equal(x,y) for x,y in zip(one,two))
 print('PCG repeated-seed bit-identical',len(one[0]),'escaped',one[3],'remaining')
except Exception as e:
 print('PCG unavailable:',type(e).__name__,str(e));raise
