"""Planar two-interface refractive connection, primary transmission only.

Two independent MC estimators integrate the same restricted optical path:
diffuse receiver -> air -> parallel dielectric -> air -> square emitter.
Internal reflections, polarization history, occlusion, finite slab boundaries,
and every other scene path are deliberately excluded. This is not BDPT.
"""
from pathlib import Path
import json,time
import numpy as np

N=150000;seeds=range(12101,12109);n=1.46;H=2.;thickness=.2;albedo=.6;side=.6;center=.5
def transmission(c,ct):
 rs=(c-n*ct)/(c+n*ct);rp=(n*c-ct)/(n*c+ct)
 return .5*((1-rs*rs)**2+(1-rp*rp)**2)
def surface(rng):
 x=center+(rng.random(N)-.5)*side;y=(rng.random(N)-.5)*side;radius=np.hypot(x,y)
 low=np.zeros(N);high=np.full(N,np.pi/2-1e-12)
 for _ in range(38):
  theta=(low+high)/2;s=np.sin(theta)/n;g=np.arcsin(s)
  dist=H*np.tan(theta)+thickness*np.tan(g)
  low=np.where(dist<radius,theta,low);high=np.where(dist>=radius,theta,high)
 theta=(low+high)/2;c=np.cos(theta);ct=np.sqrt(1-(np.sin(theta)/n)**2)
 derivative=H/(c*c)+thickness*c/(n*ct**3)
 jac=np.divide(np.sin(theta),radius*derivative,out=np.full(N,1/(H+thickness/n)**2),where=radius>1e-14)
 throughput=transmission(c,ct)
 val=(albedo/np.pi)*c*throughput*jac*side**2
 return val.mean(),float(np.max(np.abs(H*np.tan(theta)+thickness*np.sin(theta)/n/ct-radius)))
def hemisphere(rng):
 c=rng.random(N);phi=2*np.pi*rng.random(N);s=np.sqrt(1-c*c);ct=np.sqrt(1-(s/n)**2)
 radius=H*s/c+thickness*s/n/ct;x=radius*np.cos(phi);y=radius*np.sin(phi)
 hit=(np.abs(x-center)<=side/2)&(np.abs(y)<=side/2)
 val=2*albedo*c*transmission(c,ct)*hit
 return val.mean(),int(hit.sum())

out=[]
for seed in seeds:
 rng=np.random.default_rng(seed);start=time.perf_counter();a,err=surface(rng);ta=time.perf_counter()-start
 start=time.perf_counter();b,hits=hemisphere(rng);tb=time.perf_counter()-start
 out.append({'seed':seed,'surface_connection':float(a),'surface_seconds':ta,'geometry_max_error_m':err,'hemisphere_walk':float(b),'hemisphere_seconds':tb,'hits':hits})
 print(seed,a,b,'hits',hits,'geometry_err_m',err,'seconds',ta,tb,flush=True)
x=np.array([q['surface_connection'] for q in out]);y=np.array([q['hemisphere_walk'] for q in out]);d=x-y
summary={'N_per_seed':N,'seeds':list(seeds),'results':out,'surface_mean':float(x.mean()),'hemisphere_mean':float(y.mean()),'surface_seed_sd':float(x.std(ddof=1)),'hemisphere_seed_sd':float(y.std(ddof=1)),'difference_mean':float(d.mean()),'difference_se':float(d.std(ddof=1)/np.sqrt(len(d))),'max_geometry_error_m':max(v['geometry_max_error_m'] for v in out),'limits':'Planar infinite slab, no absorption, no internal reflections, no occlusion; not BDPT, not FHD, not GPU, no measured lamp.'}
assert summary['max_geometry_error_m']<1e-8
assert abs(summary['difference_mean'])<5*summary['difference_se']
print(json.dumps(summary,indent=2));path=Path('renderer/output121-bdpt');path.mkdir(exist_ok=True);(path/'planar.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
