"""Multiple specular path families through an ideal eccentric spherical shell.

This is a 2-D axial reduction of a 3-D rotationally symmetric scene. Roots
are found by sign scans and may miss tangencies/close pairs. Not the office.
"""
from pathlib import Path
import json,time
import numpy as np
from scipy.optimize import brentq
import halogen122_curved as old

RI,RO,IOR,SOURCE,PLANE,EPS=old.RI,old.RO,old.IOR,old.SOURCE,old.PLANE,old.EPS
patterns={'TT':('TT',0),'TRRT':('TRRT',6),'RTT':('RTT',1),'TRTTT':('TRTTT',2),
          'RRTT':('RRTT',3),'RTRTTT':('RTRTTT',5),'TRTRTT':('TRTRTT',10),'TRTTRTTT':('TRTTRTTT',18)}
def trace(theta,pattern):
 theta=np.asarray(theta,dtype=float);d=np.stack((np.sin(theta),np.zeros_like(theta),np.cos(theta)),axis=-1)
 p=np.broadcast_to(np.array([0.,0.,SOURCE]),d.shape).copy();w=np.ones_like(theta);valid=np.ones_like(theta,dtype=bool);exited=np.zeros_like(theta,dtype=bool)
 for j,action in enumerate(pattern):
  ti=old.intersect(p,d,RI);to=old.intersect(p,d,RO);inner=ti<to;dist=np.minimum(ti,to);ok=np.isfinite(dist)&valid&~exited
  pp=p+np.where(ok,dist,0)[...,None]*d;rr=np.where(inner,RI,RO);outward=np.where(inner[...,None],-pp/rr[...,None],pp/rr[...,None]);enter=np.sum(d*outward,axis=-1)<0
  norm=np.where(enter[...,None],outward,-outward);eta=np.where(enter,1/IOR,IOR);tr,refl,R,tir=old.interface(d,norm,eta)
  chosen=(action=='R');w*=np.where(ok,R if chosen else 1-R,0.);D=refl if chosen else tr
  exits=ok&~inner&~enter&(not chosen);exited|=exits;valid=ok & (~exits if j<len(pattern)-1 else exits)
  p=pp+EPS*D;d=D
 valid &= exited & (d[...,2]>0);q=(PLANE-p[...,2])/np.where(valid,d[...,2],1.)
 x=p[...,0]+q*d[...,0];qb=(2.-p[...,2])/np.where(valid,d[...,2],1.);blockx=p[...,0]+qb*d[...,0]
 return np.where(valid,np.abs(x),np.nan),np.where(valid,w,0.),np.where(valid,np.abs(blockx),np.nan)

def roots(target,pattern,grid=32769):
 theta=np.linspace(0,np.pi,grid);r,_,_=trace(theta,pattern);f=r-target
 idx=np.flatnonzero(np.isfinite(f[:-1])&np.isfinite(f[1:])&(f[:-1]*f[1:]<0));out=[]
 for i in idx:
  root=brentq(lambda z:float(trace(z,pattern)[0])-target,theta[i],theta[i+1],xtol=1e-13)
  rr,w,b=trace(root,pattern);h=1e-5;der=(trace(root+h,pattern)[0]-trace(root-h,pattern)[0])/(2*h);der2=(trace(root+h/2,pattern)[0]-trace(root-h/2,pattern)[0])/h
  out.append({'theta_rad':float(root),'radius_m':float(rr),'weight':float(w),'derivative':float(der),'derivative_half':float(der2),'density_per_m':float(.5*np.sin(root)*w/abs(der)),'blocked':bool(.2<b<.5)})
 return out

def walk(n,seed):
 rng=np.random.default_rng(seed);mu=rng.uniform(-1,1,n);phi=rng.uniform(0,2*np.pi,n);s=np.sqrt(1-mu*mu)
 d=np.stack((s*np.cos(phi),s*np.sin(phi),mu),axis=1);p=np.tile([0.,0.,SOURCE],(n,1));active=np.ones(n,bool);escaped=np.zeros(n,bool);bits=np.zeros(n,np.uint64);steps=np.zeros(n,np.uint8)
 for k in range(64):
  idx=np.flatnonzero(active)
  if not len(idx):break
  P=p[idx];D=d[idx];ti=old.intersect(P,D,RI);to=old.intersect(P,D,RO);inner=ti<to;dist=np.minimum(ti,to);ok=np.isfinite(dist)
  active[idx[~ok]]=False;idx=idx[ok];P=P[ok]+dist[ok,None]*D[ok];D=D[ok];inner=inner[ok]
  radius=np.where(inner,RI,RO);outward=np.where(inner[:,None],-P/radius[:,None],P/radius[:,None]);enter=np.sum(D*outward,axis=1)<0;normal=np.where(enter[:,None],outward,-outward)
  tr,refl,R,_=old.interface(D,normal,np.where(enter,1/IOR,IOR));reflected=rng.random(len(idx))<R
  bits[idx]|=(reflected.astype(np.uint64)<<np.uint64(k));steps[idx]+=1;D=np.where(reflected[:,None],refl,tr)
  out=(~inner)&(~enter)&(~reflected);escaped[idx[out]]=True;active[idx[out]]=False;p[idx]=P+EPS*D;d[idx]=D
 valid=escaped&(d[:,2]>0);q=(PLANE-p[:,2])/np.where(valid,d[:,2],1.);r=np.hypot(p[:,0]+q*d[:,0],p[:,1]+q*d[:,1])
 qb=(2.-p[:,2])/np.where(valid,d[:,2],1.);br=np.hypot(p[:,0]+qb*d[:,0],p[:,1]+qb*d[:,1]);blocked=(br>.2)&(br<.5)
 return valid,r,blocked,bits,steps,int(active.sum())

def main():
 target=.65;half=.04;seeds=range(12301,12317);N=800000;out=Path('renderer/output123-multiroot');out.mkdir(exist_ok=True)
 rootsets={name:roots(target,pat) for name,(pat,_) in patterns.items()}
 for name,rs in rootsets.items():print('roots',name,json.dumps(rs),flush=True)
 nodes,quad=np.polynomial.legendre.leggauss(16);pred={}
 for name,(pat,_) in patterns.items():
  vals=[];vis=[]
  for u,q in zip(nodes,quad):
   rs=roots(target+half*float(u),pat,grid=8193);vals.append(float(q)*sum(a['density_per_m'] for a in rs));vis.append(float(q)*sum(a['density_per_m'] for a in rs if not a['blocked']))
  pred[name]={'all':half*sum(vals),'unblocked':half*sum(vis)}
 rows=[]
 for seed in seeds:
  start=time.perf_counter();valid,r,blocked,bits,steps,left=walk(N,seed);hit=valid&(r>=target-half)&(r<=target+half)
  row={'seed':seed,'remaining':left,'seconds':time.perf_counter()-start,'total_hits':int(hit.sum())}
  for name,(pat,mask) in patterns.items():
   m=hit&(steps==len(pat))&(bits==mask);row[name]={'hits':int(m.sum()),'unblocked':int((m&~blocked).sum())}
  rows.append(row);print('walk',json.dumps(row),flush=True)
 summary={}
 for name in patterns:
  a=np.array([r[name]['hits']/N for r in rows]);b=np.array([r[name]['unblocked']/N for r in rows]);summary[name]={'prediction':pred[name],'mc_mean':float(a.mean()),'mc_se':float(a.std(ddof=1)/np.sqrt(len(a))),'mc_unblocked_mean':float(b.mean()),'mc_unblocked_se':float(b.std(ddof=1)/np.sqrt(len(b)))}
 # Local stability checks for RRTT; they do not prove root completeness.
 fine=roots(target,'RRTT',grid=131073);coarse=rootsets['RRTT'];assert len(fine)==len(coarse)==3
 angle_diff=max(abs(x['theta_rad']-y['theta_rad']) for x,y in zip(coarse,fine))
 nd,qw=np.polynomial.legendre.leggauss(32);v32=half*sum(float(q)*sum(x['density_per_m'] for x in roots(target+half*float(u),'RRTT',8193) if not x['blocked']) for u,q in zip(nd,qw))
 stability={'family':'RRTT','root_grid_counts':[32769,131073],'max_root_angle_diff':angle_diff,'unblocked_integral_16':pred['RRTT']['unblocked'],'unblocked_integral_32':v32,'quadrature_difference':abs(v32-pred['RRTT']['unblocked'])}
 assert angle_diff<1e-8 and stability['quadrature_difference']<1e-8
 data={'geometry':{'inner_m':RI,'outer_m':RO,'source_z_m':SOURCE,'receiver_z_m':PLANE,'target_radius_m':target,'halfwidth_m':half,'blocker_z_m':2.,'blocker_annulus_m':[.2,.5],'ior':IOR},'roots':rootsets,'summary':summary,'stability':stability,'seeds':list(seeds),'rays_per_seed':N,'walk':rows,'limits':'2D axial symmetry, eight chosen event patterns, no spectral dispersion or polarization history; sign-change roots may miss tangent or close solutions. Not measured lamp or full office.'}
 assert all(r['remaining']==0 for r in rows)
 for name,s in summary.items():
  assert abs(s['mc_mean']-s['prediction']['all'])<max(5*s['mc_se'],5/N)
  assert abs(s['mc_unblocked_mean']-s['prediction']['unblocked'])<max(5*s['mc_unblocked_se'],5/N)
 print(json.dumps(data,indent=2),flush=True);(out/'results.json').write_text(json.dumps(data,indent=2),encoding='utf8')
if __name__=='__main__':main()
