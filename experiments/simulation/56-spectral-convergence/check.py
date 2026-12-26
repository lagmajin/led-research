from pathlib import Path
import numpy as np
import struct,zlib

root=Path(__file__).resolve().parents[2]; data=np.loadtxt(root/'fluorescent/52-measured-temperature-spd/osram_18w_840_temperature.csv',delimiter=',',skiprows=1)
w=data[(data[:,0]>=380)&(data[:,0]<=780),0]; light=np.interp(w,data[:,0],data[:,4]);
def ga(mu,lo,hi=None):
 s=lo if hi is None else np.where(w<mu,lo,hi)
 return np.exp(-.5*((w-mu)/s)**2)
cmf=np.array([1.056*ga(599.8,37.9,31)+.362*ga(442,16,26.7)-.065*ga(501.1,20.4,26.2),.821*ga(568.8,46.9,40.5)+.286*ga(530.9,16.3,31.1),1.217*ga(437,11.8,36)+.681*ga(459,26,13.8)]).T
weights=np.empty(len(w)); weights[1:-1]=(w[2:]-w[:-2])/2; weights[0]=(w[1]-w[0])/2; weights[-1]=(w[-1]-w[-2])/2; light/=np.sum(light*cmf[:,1]*weights)
# Floor and ceiling grey; left wall red; right wall blue; front and back neutral.
rho=np.array([np.full_like(w,.72),np.full_like(w,.8),.05+.8*ga(620,55),.05+.8*ga(460,45),np.full_like(w,.65),np.full_like(w,.65)])
n=96; samples=512; K=4;rng=np.random.default_rng(20261226);grid=np.linspace(-2.9,2.9,n);xx,yy=np.meshgrid(grid,grid); initial=np.stack([xx.ravel(),yy.ravel(),np.zeros(n*n)],axis=1)
lightpos=np.array([0.,0.,3.]);center=np.array([0.,0.,1.5]);radius=.32
normals=np.array([[0,0,1],[0,0,-1],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]],float)
def sphere_hit(p,d,dist):
 oc=p-center;b=np.sum(oc*d,axis=1);c=np.sum(oc*oc,axis=1)-radius**2;disc=b*b-c;t=-b-np.sqrt(np.maximum(disc,0));return (disc>=0)&(t>1e-5)&(t<dist-1e-5)
def trace(p,d):
 # Six inward-facing planes of a 6 x 6 x 4 box.
 ts=np.full((len(p),6),np.inf)
 for k,(ax,plane,sign) in enumerate([(2,0,-1),(2,4,1),(0,-3,-1),(0,3,1),(1,-3,-1),(1,3,1)]):
  good=d[:,ax]*sign>1e-12;ts[good,k]=(plane-p[good,ax])/d[good,ax]
 ts[ts<1e-6]=np.inf; idx=np.argmin(ts,axis=1);dist=ts[np.arange(len(p)),idx];return idx,dist
# Direct and each bounce kept separately, with spectral quadrature at every sampled path.
# Preintegrate each reachable count of surface types; additive IDs keep the
# product of spectral reflectances exact under this quadrature.
from itertools import combinations_with_replacement
powers=6**np.arange(6); lut=np.zeros((6**6,3))
for size in range(1,K+2):
 for seq in combinations_with_replacement(range(6),size):
  counts=np.bincount(seq,minlength=6); key=int(counts@powers)
  product=np.prod(rho**counts[:,None],axis=0)
  lut[key]=(product*(light*weights))@cmf
def other_lut(step):
 global w
 old=w; w=np.arange(380.,781.,step); source=np.interp(w,data[:,0],data[:,4]); c=np.array([1.056*ga(599.8,37.9,31)+.362*ga(442,16,26.7)-.065*ga(501.1,20.4,26.2),.821*ga(568.8,46.9,40.5)+.286*ga(530.9,16.3,31.1),1.217*ga(437,11.8,36)+.681*ga(459,26,13.8)]).T
 q=np.full(w.size,step);q[[0,-1]]=step/2;source/=np.sum(source*c[:,1]*q)
 r=np.array([np.full_like(w,.72),np.full_like(w,.8),.05+.8*ga(620,55),.05+.8*ga(460,45),np.full_like(w,.65),np.full_like(w,.65)])
 result=np.zeros_like(lut)
 for size in range(1,K+2):
  for seq in combinations_with_replacement(range(6),size):
   counts=np.bincount(seq,minlength=6);result[int(counts@powers)]=(np.prod(r**counts[:,None],axis=0)*(source*q))@c
 w=old
 return result
test_counts=np.array([1,1,2,0,1,0]); test_key=int(test_counts@powers)
test_direct=(np.prod(rho**test_counts[:,None],axis=0)*(light*weights))@cmf
assert np.allclose(lut[test_key],test_direct,rtol=1e-14,atol=1e-14)
lut1=other_lut(1.);lut10=other_lut(10.)
parts=np.zeros((3,K+1,n*n,3)); compare=np.zeros((2,n*n,3)); batch=64
for start in range(0,n*n,batch):
 end=min(start+batch,n*n);count=end-start;p=np.repeat(initial[start:end],samples,axis=0);N=len(p); ids=np.zeros(N,dtype=int); key=np.zeros(N,dtype=np.int64);alive=np.ones(N,dtype=bool)
 for depth in range(K+1):
  key+=powers[ids];normal=normals[ids];v=lightpos-p;dist=np.linalg.norm(v,axis=1);direction=v/dist[:,None];cos=np.maximum(np.sum(normal*direction,axis=1),0);visible=~sphere_hit(p,direction,dist); weight=alive*cos*visible/(dist*dist)
  xyz=lut[key]; contrib=(xyz*weight[:,None]).reshape(count,samples,3)
  for j,ns in enumerate([48,128,512]):
   parts[j,depth,start:end]=contrib[:,:ns].mean(axis=1)
  for j,table in enumerate([lut1,lut10]):
   compare[j,start:end]+=(table[key]*weight[:,None]).reshape(count,samples,3).mean(axis=1)
  if depth==K:break
  u=rng.random(N);v=rng.random(N);rr=np.sqrt(u);phi=2*np.pi*v; tangent=np.cross(normal,np.array([0.,0.,1.]));vertical=np.linalg.norm(tangent,axis=1)<.1;tangent[vertical]=np.cross(normal[vertical],np.array([0.,1.,0.]));tangent/=np.linalg.norm(tangent,axis=1)[:,None];bitangent=np.cross(normal,tangent)
  direction=rr[:,None]*np.cos(phi)[:,None]*tangent+rr[:,None]*np.sin(phi)[:,None]*bitangent+np.sqrt(1-u)[:,None]*normal
  newids,distance=trace(p,direction);alive &= ~sphere_hit(p,direction,distance);p=p+direction*distance[:,None];ids=newids
M=np.array([[3.2406,-1.5372,-.4986],[-.9689,1.8758,.0415],[.0557,-.204,1.057]])
def render(x):
 c=np.clip((x@M.T).reshape(n,n,3)*5,0,1);return np.where(c<=.0031308,12.92*c,1.055*c**(1/2.4)-.055)
sums=np.cumsum(parts,axis=1); canvas=np.concatenate([render(sums[2,i]) for i in [0,1,4]],axis=1);pix=(255*np.clip(canvas,0,1)+.5).astype('uint8')
def ch(t,d):return struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d)&0xffffffff)
h,width,_=pix.shape;raw=b''.join(b'\0'+row.tobytes() for row in pix);out=Path(__file__).with_name('multibounce_fine.png');out.write_bytes(b'\x89PNG\r\n\x1a\n'+ch(b'IHDR',struct.pack('>IIBBBBB',width,h,8,2,0,0,0))+ch(b'IDAT',zlib.compress(raw,9))+ch(b'IEND',b''))
print('bounces mean_Y center_Y left_X_over_Y right_Z_over_Y')
ci=np.argmin(np.linalg.norm(initial,axis=1));left=np.argmin(np.linalg.norm(initial-np.array([-2.3,0,0]),axis=1));right=np.argmin(np.linalg.norm(initial-np.array([2.3,0,0]),axis=1))
for j,ns in enumerate([48,128,512]):
 a=sums[j,4];print(ns,*(f'{v:.6f}' for v in [a[:,1].mean(),a[ci,1],a[left,0]/a[left,1],a[right,2]/a[right,1]]))
for j,ns in enumerate([48,128]):
 a=sums[j,4];b=sums[2,4];print('difference_to_512',ns,'Y_RMSE',f'{np.sqrt(np.mean((a[:,1]-b[:,1])**2)):.8f}')
ref=sums[2,4]
for j,label in enumerate(['1nm','10nm']):
 diff=compare[j]-ref
 print('spectral_grid',label,'relative_XYZ_RMSE',f'{np.linalg.norm(diff)/np.linalg.norm(ref):.8f}','mean_Y_pct',f'{100*(compare[j,:,1].mean()/ref[:,1].mean()-1):+.6f}')
assert parts[2,0,ci,1]==0 and parts[2,1,ci,1]>0
assert np.all(parts>=0) and np.isfinite(parts).all()
assert np.all(np.diff(sums[:,:,:,1],axis=1)>=-1e-14)
print('assert: passed; image:',out)
