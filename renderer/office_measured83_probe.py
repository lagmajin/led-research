"""Spectral cosine-hemisphere irradiance probes, in lux, at desk height."""
import csv,json,time
from pathlib import Path
import numpy as np
import mitsuba as mi,drjit as dr

def direct(scene,points,mode,grid=64):
 import office_measured83_source as src
 profile,flux,*_=src.calibration(); q=(np.arange(grid)+.5)/grid-.5;xx,yy=np.meshgrid(q*.0127,q*.29845); local=np.stack([xx.ravel(),yy.ravel(),np.zeros(xx.size)],axis=1)
 total=np.zeros(len(points));i0=float(profile.values[0,0]); area=src.AREA
 for x,y,z in src.POS:
  target=local+np.array([x,y,z]); delta=target[None,:,:]-points[:,None,:];dist=np.linalg.norm(delta,axis=2);v=delta/dist[:,:,None];mu=v[:,:,2]
  ray=mi.Ray3f(); origin=np.broadcast_to(points[:,None,:],delta.shape).reshape(-1,3);direction=v.reshape(-1,3)
  ray.o=mi.Point3f(*[mi.Float(a) for a in origin.T]);ray.d=mi.Vector3f(*[mi.Float(a) for a in direction.T]);ray.maxt=mi.Float((dist-1e-4).ravel());blocked=np.asarray(scene.ray_test(ray),dtype=bool).reshape(dist.shape)
  # Incoming unit vector points to light; IES uses local up as nadir.
  val=profile.shape(v.reshape(-1,3)).reshape(dist.shape)*profile.maximum/i0
  radiance=(i0/area*val/np.maximum(mu,1e-8) if mode=='measured' else flux/(np.pi*area))
  total+=area*np.mean(np.where((mu>0)&~blocked,radiance*mu*mu/(dist*dist),0.),axis=1)
 return total

def desk_direct(scene,points,samples,seed,cie_integral):
 emitters=[e for e in scene.emitters() if not hasattr(e,'prepare')]
 if len(emitters)!=1:raise RuntimeError('expected one standard desk area emitter')
 emitter=emitters[0]; values=[]
 for j,p in enumerate(points):
  rng=np.random.default_rng(seed+10000+j);sample=rng.random((samples,2),dtype=np.float32);wl=rng.random(samples,dtype=np.float32)
  it=dr.zeros(mi.Interaction3f,samples);it.p=mi.Point3f(*p.tolist());it.wavelengths,weight=mi.sample_rgb_spectrum(mi.sample_shifted(mi.Float(wl)))
  ds,L=emitter.sample_direction(it,mi.Point2f(mi.Float(sample[:,0]),mi.Float(sample[:,1])),True)
  ray=mi.Ray3f();ray.o=it.p;ray.d=ds.d;ray.maxt=dr.maximum(ds.dist-1e-4,0.);blocked=scene.ray_test(ray)
  value=dr.select(~blocked,L*dr.maximum(ds.d.z,0.),0.);xyz=mi.spectrum_to_xyz(value*weight,it.wavelengths)
  v=683*cie_integral*np.asarray(xyz[1],dtype=np.float64);values.append((float(v.mean()),float(v.std(ddof=1)/np.sqrt(samples))))
 return np.asarray(values)

def run(scene,out,samples,seed,depth,mode,grid,lights):
 # Plane points are just above the replacement desktop (z=18.965 m).
 # Geometry/occlusion is identical to the camera image; all sensors are points.
 points=np.array([(x,y,18.97) for y in np.linspace(20.99,21.24,7) for x in np.linspace(3.65,4.40,7)])
 wavelengths=np.arange(360.,831.); ybar=np.asarray(mi.cie1931_xyz(mi.Float(wavelengths))[1],dtype=float)
 cie_integral=float(np.trapezoid(ybar,wavelengths)); results=[]; start=time.perf_counter()
 for row in range(7):
  pts=points[row*7:row*7+7];rng=np.random.default_rng(seed+1000+row);N=len(pts)*samples
  uv=rng.random((N,2),dtype=np.float32); wl=rng.random(N,dtype=np.float32)
  r=np.sqrt(uv[:,0]);phi=2*np.pi*uv[:,1]
  ray=mi.Ray3f();ray.o=mi.Point3f(*[mi.Float(a) for a in np.repeat(pts,samples,axis=0).T]);ray.d=mi.Vector3f(mi.Float(r*np.cos(phi)),mi.Float(r*np.sin(phi)),mi.Float(np.sqrt(1-uv[:,0])));ray.time=0
  ray.wavelengths,inv_pdf=mi.sample_rgb_spectrum(mi.sample_shifted(mi.Float(wl)))
  sampler=mi.load_dict({'type':'independent'});sampler.seed(seed+1000+row,N)
  value,valid=scene.integrator().sample(scene,sampler,ray)
  # Remove directly visible emitter hits: they are integrated with explicit
  # shadowed area quadrature below, leaving indirect transport here.
  si=scene.ray_intersect(ray);em=si.emitter(scene);hit=si.is_valid() & (em != None)
  emission=dr.select(hit,em.eval(si,hit),mi.Spectrum(0.))
  value=value-emission
  xyz=mi.spectrum_to_xyz(value*inv_pdf,ray.wavelengths);lx=np.pi*683*cie_integral*np.asarray(xyz[1],dtype=np.float64).reshape(len(pts),samples)
  assert np.isfinite(lx).all();results.extend([(float(v.mean()),float(v.std(ddof=1)/np.sqrt(samples))) for v in lx]);print('probe row',row+1,'/',7,flush=True)
 results=np.asarray(results); d=direct(scene,points,mode,grid) if lights in ('ceiling','both') else np.zeros(len(points))
 if lights in ('desk','both'):
  desk=desk_direct(scene,points,samples,seed,cie_integral);d+=desk[:,0];results[:,1]=np.hypot(results[:,1],desk[:,1])
 results[:,0]+=d
 with (out/'illuminance.csv').open('w',encoding='utf8',newline='') as f:
  c=csv.writer(f);c.writerow(['x_m','y_m','z_m','illuminance_lx','stochastic_stderr_lx','direct_lx']);c.writerows([(*p,*v,di) for p,v,di in zip(points,results,d)])
 z=np.asarray(results);info={'points':49,'direct_grid':grid,'samples_per_point':samples,'seed':seed,'depth':depth,'cie_y_integral_nm':cie_integral,'mean_lx':float(z[:,0].mean()),'min_lx':float(z[:,0].min()),'max_lx':float(z[:,0].max()),'max_stderr_lx':float(z[:,1].max()),'elapsed_s':time.perf_counter()-start};(out/'illuminance_summary.json').write_text(json.dumps(info,indent=2),encoding='utf8');print('probe',info,flush=True)
