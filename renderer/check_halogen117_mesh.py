"""Compare actual GPU polygon-mesh first hits with independent plane equations."""
from pathlib import Path
import numpy as np
import office_realistic
import mitsuba as mi
import halogen114

mi.set_variant('cuda_ad_spectral');N=24;r0=.0065;h=.039;k=(.021-r0)/h
path=halogen114.DATA/'cone-facets-test.ply';halogen114.reflector_mesh(path,n=N,inner_top=r0)
scene=mi.load_dict({'type':'scene','mirror':{'type':'ply','filename':str(path.resolve()),'to_world':mi.ScalarTransform4f.translate([0,0,h])@mi.ScalarTransform4f.scale([1,1,-1]),'bsdf':{'type':'conductor','material':'none'}}})
rng=np.random.default_rng(117);count=10000;theta=rng.uniform(0,np.deg2rad(85),count);phi=rng.uniform(0,2*np.pi,count)
dx=np.sin(theta)*np.cos(phi);dy=np.sin(theta)*np.sin(phi);dz=np.cos(theta);z0=.012
dirs=mi.Vector3f(dx.astype('float32'),dy.astype('float32'),dz.astype('float32'))
ori=mi.Point3f(np.zeros(count,dtype='float32'),np.zeros(count,dtype='float32'),np.full(count,z0,dtype='float32'))
si=scene.ray_intersect(mi.Ray3f(ori,dirs));observed=np.asarray(si.t)
alpha=(np.arange(N)+.5)*2*np.pi/N;c=np.cos(np.pi/N)
den=dx[:,None]*np.cos(alpha)+dy[:,None]*np.sin(alpha)-c*k*dz[:,None]
tcand=np.divide(c*(r0+k*z0),den,out=np.full_like(den,np.inf),where=den>0)
wall=tcand.min(axis=1);opening=(h-z0)/dz;valid=wall<opening
error=observed[valid]-wall[valid];relative=np.sqrt(np.mean((error/wall[valid])**2))
print('facets',N,'rays',count,'expected_wall_hits',valid.sum(),'missing',np.count_nonzero(~np.isfinite(observed[valid])),'relative_rms',relative,'max_abs_m',np.max(np.abs(error)))
assert np.isfinite(observed[valid]).all() and relative<1e-4
