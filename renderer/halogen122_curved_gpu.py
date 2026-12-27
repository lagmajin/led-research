"""GPU forward-ray cross-check of hypothetical axial spherical shell.

Not an office renderer and not a manifold connector. Full interface branch
sampling, circular blocker after exiting, unpolarized per-event Fresnel.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
import office_realistic
import mitsuba as mi
import drjit as dr

p=argparse.ArgumentParser();p.add_argument('--rays',type=int,default=800000);p.add_argument('--seeds',type=int,default=4);p.add_argument('--variant',choices=('cuda_ad_rgb','llvm_ad_rgb'),default='cuda_ad_rgb');p.add_argument('--output',type=Path,default=Path('renderer/output122-curved-gpu'));a=p.parse_args()
assert a.rays>0 and a.seeds>=2;mi.set_variant(a.variant);a.output.mkdir(exist_ok=True)
N=a.rays;RI=.75;RO=1.;IOR=1.46;EPS=5e-6;MAX=64
def sphere(p,d,r):
 b=dr.dot(p,d);c=dr.dot(p,p)-r*r;disc=b*b-c;s=dr.sqrt(dr.maximum(disc,0.));lo=-b-s;hi=-b+s
 return dr.select(disc<0,dr.inf,dr.select(lo>EPS,lo,dr.select(hi>EPS,hi,dr.inf)))
def run(seed):
 lane=dr.arange(mi.UInt32,N);rng=mi.PCG32(size=N,initstate=mi.UInt64(seed),initseq=mi.UInt64(lane)+mi.UInt64(0x9e3779b9))
 z=2*rng.next_float32()-1;phi=2*np.pi*rng.next_float32();s=dr.sqrt(dr.maximum(0,1-z*z))
 d=mi.Vector3f(s*dr.cos(phi),s*dr.sin(phi),z);pos=dr.full(mi.Point3f,[0,0,.4],N)
 active=dr.full(mi.Bool,True,N);escaped=dr.full(mi.Bool,False,N);refl=dr.zeros(mi.UInt32,N);glass=dr.zeros(mi.UInt32,N);tirs=dr.zeros(mi.UInt32,N);step=dr.zeros(mi.UInt32,N)
 def cond(pos,d,active,escaped,refl,glass,tirs,step,rng):return active&(step<MAX)
 def body(pos,d,active,escaped,refl,glass,tirs,step,rng):
  ti=sphere(pos,d,RI);to=sphere(pos,d,RO);inner=ti<to;dist=dr.minimum(ti,to);valid=active&dr.isfinite(dist)
  P=pos+dr.select(valid,dist,0.)*d;outward=dr.select(inner,-P/RI,P/RO);enter=dr.dot(d,outward)<0
  normal=dr.select(enter,outward,-outward);ci=dr.maximum(-dr.dot(d,normal),0.);eta=dr.select(enter,1/IOR,IOR)
  sin2=eta*eta*dr.maximum(0.,1-ci*ci);tir=sin2>=1;ct=dr.sqrt(dr.maximum(0.,1-sin2))
  rs=((eta*ci-ct)/dr.maximum(eta*ci+ct,1e-15))**2;rp=((ci-eta*ct)/dr.maximum(ci+eta*ct,1e-15))**2
  R=dr.select(tir,1.,.5*(rs+rp));reflect=rng.next_float32(valid)<R
  reflected=d+2*ci*normal;refracted=eta*d+(eta*ci-ct)*normal;D=dr.select(reflect,reflected,refracted)
  out=valid&~inner&~enter&~reflect;escaped|=out
  refl=dr.select(valid&reflect,refl+1,refl);glass=dr.select(valid&reflect&~enter,glass+1,glass);tirs=dr.select(valid&tir,tirs+1,tirs)
  return dr.select(valid,P+EPS*D,pos),dr.select(valid,D,d),valid&~out,escaped,refl,glass,tirs,step+1,rng
 pos,d,active,escaped,refl,glass,tirs,step,rng=dr.while_loop((pos,d,active,escaped,refl,glass,tirs,step,rng),cond,body,mode='symbolic',max_iterations=MAX)
 forward=escaped&(d.z>0);q=(3.-pos.z)/dr.select(forward,d.z,1.);rx=pos.x+q*d.x;ry=pos.y+q*d.y;r=dr.sqrt(rx*rx+ry*ry)
 qb=(2.-pos.z)/dr.select(forward,d.z,1.);bx=pos.x+qb*d.x;by=pos.y+qb*d.y;br=dr.sqrt(bx*bx+by*by)
 blocked=(br>.2)&(br<.5);hit=forward&(r>=.61)&(r<=.69)
 def count(x):return int(np.asarray(dr.sum(mi.UInt32(x)))[0])
 dr.eval(pos,d,active,escaped,refl,glass,tirs)
 return {'all_hits':count(hit),'primary':count(hit&(refl==0)),'reflected':count(hit&(refl>0)),'glass_internal_reflected':count(hit&(glass>0)),'blocked_hits':count(hit&blocked),'primary_unblocked':count(hit&(refl==0)&~blocked),'glass_internal_reflected_unblocked':count(hit&(glass>0)&~blocked),'TIR_events':int(np.asarray(dr.sum(tirs))[0]),'remaining':count(active)}
rows=[]
for seed in range(12251,12251+a.seeds):
 start=time.perf_counter();x=run(seed);x.update({'seed':seed,'seconds_wall_including_jit_and_readback':time.perf_counter()-start});rows.append(x);print(json.dumps(x),flush=True)
rates=np.array([x['primary']/N for x in rows]);data={'rays':N,'seeds':a.seeds,'rows':rows,'mean_primary_rate':float(rates.mean()),'primary_rate_seed_se':float(rates.std(ddof=1)/np.sqrt(len(rates))),'cpu_quadrature':0.0036045102799866597,'eps_m':EPS,'limits':'Toy spherical shell only; float32, fixed ray offset, unpolarized per event, finite events, no office, no measured device.'}
assert all(x['remaining']==0 and x['primary_unblocked']==0 for x in rows)
(a.output/'result.json').write_text(json.dumps(data,indent=2),encoding='utf8');print(json.dumps(data),flush=True)
