"""Experimental concentric spherical shell: primary refractive connection.

Hypothetical lamp: axial point source in air cavity, homogeneous lossless
shell, plane target. It is NOT the measured lamp or the capsule geometry.
"""
import json,time
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

RI=.75;RO=1.;IOR=1.46;SOURCE=.4;PLANE=3.;EPS=1e-8

def intersect(p,d,r):
 b=np.sum(p*d,axis=-1);c=np.sum(p*p,axis=-1)-r*r;disc=b*b-c
 s=np.sqrt(np.maximum(disc,0));lo=-b-s;hi=-b+s
 return np.where(disc<0,np.inf,np.where(lo>EPS,lo,np.where(hi>EPS,hi,np.inf)))

def interface(d,normal,eta):
 eta=np.asarray(eta)
 ci=np.maximum(0,-np.sum(d*normal,axis=-1));sin2=eta*eta*np.maximum(0,1-ci*ci);tir=sin2>=1;ct=np.sqrt(np.maximum(0,1-sin2))
 rs=((eta*ci-ct)/np.maximum(eta*ci+ct,1e-15))**2
 rp=((ci-eta*ct)/np.maximum(ci+eta*ct,1e-15))**2
 R=np.where(tir,1.,(rs+rp)/2)
 refr=eta[...,None]*d+(eta*ci-ct)[...,None]*normal
 refl=d+2*ci[...,None]*normal
 return refr,refl,R,tir

def primary(theta):
 theta=np.asarray(theta);d=np.stack((np.sin(theta),np.zeros_like(theta),np.cos(theta)),axis=-1)
 p=np.broadcast_to(np.array([0.,0.,SOURCE]),d.shape).copy();v=intersect(p,d,RI);p=p+v[...,None]*d
 normal=-p/RI;d,_,R1,tir1=interface(d,normal,1/IOR);weight=1-R1
 v=intersect(p+EPS*d,d,RO);p=p+(v+EPS)[...,None]*d
 normal=-p/RO;d,_,R2,tir2=interface(d,normal,IOR);weight*=1-R2
 valid=~tir1&~tir2&(d[...,2]>0);q=(PLANE-p[...,2])/np.where(valid,d[...,2],1.)
 x=p[...,0]+q*d[...,0];return np.where(valid,np.abs(x),np.nan),np.where(valid,weight,0),np.where(valid,p[...,0]+(2.-p[...,2])/np.where(valid,d[...,2],1.)*d[...,0],np.nan)

def roots_for(target,grid=16001):
 theta=np.linspace(0,np.pi,grid);r,_,_=primary(theta);f=r-target;roots=[]
 for i in np.flatnonzero(np.isfinite(f[:-1])&np.isfinite(f[1:])&(f[:-1]*f[1:]<0)):
  root=brentq(lambda x:float(primary(x)[0])-target,theta[i],theta[i+1],xtol=1e-13);roots.append(root)
 return roots

def connection(target,blocked=False):
 records=[]
 for theta in roots_for(target):
  r,w,block=primary(theta);eps=1e-5;rp=primary(theta+eps)[0];rm=primary(theta-eps)[0];der=(rp-rm)/(2*eps)
  derhalf=(primary(theta+eps/2)[0]-primary(theta-eps/2)[0])/eps
  visible=not (blocked and .2<abs(block)<.5)
  density=.5*np.sin(theta)*w/abs(der) if visible else 0.
  records.append({'theta_rad':float(theta),'r':float(r),'derivative':float(der),'derivative_half_step':float(derhalf),'relative_step_difference':float(abs(der-derhalf)/abs(derhalf)),'weight':float(w),'blocked':not visible,'probability_density_per_m':float(density)})
 return records

def random_walk(N,seed,max_events=64):
 rng=np.random.default_rng(seed);mu=rng.uniform(-1,1,N);phi=rng.uniform(0,2*np.pi,N);s=np.sqrt(1-mu*mu)
 d=np.stack((s*np.cos(phi),s*np.sin(phi),mu),axis=1);p=np.tile([0.,0.,SOURCE],(N,1));active=np.ones(N,bool);escaped=np.zeros(N,bool);reflections=np.zeros(N,np.int32);glass_reflections=np.zeros(N,np.int32);tirs=np.zeros(N,np.int32)
 for _ in range(max_events):
  if not active.any():break
  idx=np.flatnonzero(active);P=p[idx];D=d[idx];ti=intersect(P,D,RI);to=intersect(P,D,RO);inner=ti<to;t=np.minimum(ti,to);ok=np.isfinite(t)
  if not ok.all():active[idx[~ok]]=False
  idx=idx[ok];P=P[ok]+t[ok,None]*D[ok];D=D[ok];inner=inner[ok]
  radius=np.where(inner,RI,RO);outward=np.where(inner[:,None],-P/radius[:,None],P/radius[:,None]);enter=np.sum(D*outward,axis=1)<0
  normal=np.where(enter[:,None],outward,-outward);eta=np.where(enter,1/IOR,IOR)
  tr,refl,R,tir=interface(D,normal,eta);reflected=rng.random(len(idx))<R;D=np.where(reflected[:,None],refl,tr)
  reflections[idx]+=reflected;glass_reflections[idx]+=reflected&~enter;tirs[idx]+=tir;out=(~inner)&(~enter)&(~reflected)
  escaped[idx[out]]=True;active[idx[out]]=False;p[idx]=P+EPS*D;d[idx]=D
 valid=escaped&(d[:,2]>0);u=(PLANE-p[:,2])/np.where(valid,d[:,2],1.);x=p[:,0]+u*d[:,0];y=p[:,1]+u*d[:,1];rad=np.hypot(x,y)
 ub=(2.-p[:,2])/np.where(valid,d[:,2],1.);rb=np.hypot(p[:,0]+ub*d[:,0],p[:,1]+ub*d[:,1]);block=(rb>.2)&(rb<.5)
 return valid,rad,block,reflections,glass_reflections,tirs,int(active.sum())

def main():
 out=Path('renderer/output122-curved');out.mkdir(exist_ok=True);target=.65;half=.04;N=800000
 d=np.array([[.9,0,np.sqrt(.19)]]);normal=np.array([[0.,0.,-1.]])
 _,_,R,tir_example=interface(d,normal,np.array([IOR]));assert tir_example[0] and R[0]==1.
 print('glass_inside_TIR',bool(tir_example[0]),'reflectance',float(R[0]),flush=True)
 for rt in (.1,.3,.65,1.5,3.):print('target',rt,'solutions',json.dumps(connection(rt)),flush=True)
 nodes,quad=np.polynomial.legendre.leggauss(24);targets=(.1,.3,.65,1.5,3.)
 exacts=[half*sum(float(w)*sum(x['probability_density_per_m'] for x in connection(tar+half*float(u))) for u,w in zip(nodes,quad)) for tar in targets]
 exact=exacts[2]
 nodes48,quad48=np.polynomial.legendre.leggauss(48)
 exact48=half*sum(float(w)*sum(x['probability_density_per_m'] for x in connection(target+half*float(u))) for u,w in zip(nodes48,quad48))
 exact_blocked=half*sum(float(w)*sum(x['probability_density_per_m'] for x in connection(target+half*float(u),True)) for u,w in zip(nodes,quad))
 rows=[]
 for seed in range(12201,12205):
  st=time.perf_counter();valid,r,blocked,refl,glass_refl,tir,left=random_walk(N,seed);hit=valid&(r>=target-half)&(r<=target+half)
  primary_by_bin=[int((valid&(r>=tar-half)&(r<=tar+half)&(refl==0)).sum()) for tar in targets]
  row={'seed':seed,'photons':N,'all_hits':int(hit.sum()),'primary':int((hit&(refl==0)).sum()),'primary_by_bin':primary_by_bin,'reflected':int((hit&(refl>0)).sum()),'glass_internal_reflected':int((hit&(glass_refl>0)).sum()),'blocked_hits':int((hit&blocked).sum()),'primary_unblocked':int((hit&(refl==0)&~blocked).sum()),'glass_internal_reflected_unblocked':int((hit&(glass_refl>0)&~blocked).sum()),'TIR_events':int(tir.sum()),'remaining':left,'seconds':time.perf_counter()-st};rows.append(row);print('walk',json.dumps(row),flush=True)
 primary_rate=np.mean([x['primary']/N for x in rows]);unblocked_rate=np.mean([x['primary_unblocked']/N for x in rows]);root=connection(target);rootb=connection(target,True)
 assert len(root)==1 and root[0]['relative_step_difference']<1e-6
 bybin=np.array([x['primary_by_bin'] for x in rows])/N;bin_results=[]
 for j,tar in enumerate(targets):
  mean=bybin[:,j].mean();se=bybin[:,j].std(ddof=1)/np.sqrt(len(rows));bin_results.append({'radius_m':tar,'prediction':exacts[j],'walk_mean':float(mean),'walk_se':float(se)})
  print('bin',json.dumps(bin_results[-1]),flush=True)
 data={'geometry':{'inner_m':RI,'outer_m':RO,'source_z_m':SOURCE,'plane_z_m':PLANE,'ior':IOR,'target_radius_m':target,'halfwidth_m':half,'blocker_plane_z_m':2.,'blocker_annulus_m':[.2,.5]},'roots':root,'roots_blocked':rootb,'walks':rows,'bins':bin_results,'primary_rate':float(primary_rate),'primary_unblocked_rate':float(unblocked_rate),'integrated_primary_prediction':exact,'integrated_48_point_prediction':exact48,'quadrature_grid_difference':abs(exact-exact48),'integrated_unblocked_prediction':exact_blocked,'local_primary_prediction':float(sum(x['probability_density_per_m'] for x in root)*2*half),'separate_TIR':{'tangential_incident':.9,'glass_to_air':True,'tir':bool(tir_example[0]),'reflectance':float(R[0])},'limits':'Spherical shell, isotropic point source and ideal specular interfaces; independent unpolarized Fresnel at each event (polarization state not retained). Root scan can miss tangencies or closely spaced roots; quadrature is approximate. Not measured capsule; no spatially extended filament, absorbing glass, or 3D office.'}
 assert abs(exact-exact48)<1e-8
 se=np.std([x['primary']/N for x in rows],ddof=1)/np.sqrt(len(rows));assert abs(primary_rate-exact)<5*max(se,1e-8);assert unblocked_rate==0 and exact_blocked==0
 print(json.dumps(data,indent=2));(out/'results.json').write_text(json.dumps(data,indent=2),encoding='utf8')

if __name__=='__main__':main()
