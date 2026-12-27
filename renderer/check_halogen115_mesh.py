"""Compare cone first hits to the actual 64-sided reflector mesh on CUDA."""
import numpy as np
import argparse
import office_realistic
import mitsuba as mi
import halogen114

mi.set_variant('cuda_ad_spectral')
p=argparse.ArgumentParser();p.add_argument('--inner-top-mm',type=float,default=6.);a=p.parse_args();r0=a.inner_top_mm/1000
mesh=halogen114.DATA/'cone-test.ply';halogen114.reflector_mesh(mesh, n=512,inner_top=r0)
scene=mi.load_dict({'type':'scene','mirror':{'type':'ply','filename':str(mesh.resolve()),'to_world':mi.ScalarTransform4f.translate([0,0,.039]) @ mi.ScalarTransform4f.scale([1,1,-1]),'bsdf':{'type':'conductor','material':'none'}}})
rng=np.random.default_rng(115);n=10000
theta=rng.uniform(0,np.deg2rad(85),n);phi=rng.uniform(0,2*np.pi,n)
dx=np.sin(theta)*np.cos(phi);dy=np.sin(theta)*np.sin(phi);dz=np.cos(theta)
origin=mi.Point3f(np.zeros(n,dtype='float32'),np.zeros(n,dtype='float32'),np.full(n,.012,dtype='float32'))
direction=mi.Vector3f(dx.astype('float32'),dy.astype('float32'),dz.astype('float32'))
hit=scene.ray_intersect(mi.Ray3f(origin,direction)); observed=np.asarray(hit.t)
k=(.021-r0)/.039;den=np.sin(theta)-k*dz
wall=np.divide(r0+k*.012,den,out=np.full(n,np.inf),where=den>0)
opening=(.039-.012)/dz;valid=wall<opening
err=observed[valid]-wall[valid]
nmesh=np.array(hit.n).T[valid]; norm=np.column_stack((np.cos(phi[valid]),np.sin(phi[valid]),np.full(valid.sum(),-k))); norm/=np.linalg.norm(norm,axis=1)[:,None]
angle=np.rad2deg(np.arccos(np.clip(np.abs(np.sum(nmesh*norm,axis=1)),0,1)))
print('wall_hits',valid.sum(),'relative_rms',np.sqrt(np.mean((err/wall[valid])**2)),'max_abs_m',np.max(np.abs(err)),'normal_max_deg',np.max(angle),'normal_rms_deg',np.sqrt(np.mean(angle*angle)))
assert np.isfinite(observed[valid]).all()
assert np.sqrt(np.mean((err/wall[valid])**2))<.002
