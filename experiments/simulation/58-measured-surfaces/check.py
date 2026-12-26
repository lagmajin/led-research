from pathlib import Path
import numpy as np
import struct,zlib

root=Path(__file__).resolve().parents[2]; data=np.loadtxt(root/'fluorescent/52-measured-temperature-spd/osram_18w_840_temperature.csv',delimiter=',',skiprows=1)
w=data[(data[:,0]>=380)&(data[:,0]<=780),0]; light=np.interp(w,data[:,0],data[:,4]);
def ga(mu,lo,hi=None):
 s=lo if hi is None else np.where(w<mu,lo,hi)
 return np.exp(-.5*((w-mu)/s)**2)
table=np.loadtxt(root/'simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=','); cmf=np.stack([np.interp(w,table[:,0],table[:,i]) for i in (1,2,3)],axis=1)
weights=np.empty(len(w)); weights[1:-1]=(w[2:]-w[:-2])/2; weights[0]=(w[1]-w[0])/2; weights[-1]=(w[-1]-w[-2])/2; light/=np.sum(light*cmf[:,1]*weights)
# Rudawski et al.: WF7 cherry varnished, WC9 painted wall,
# S2 red brick, WC1 painted wall. The CSV retains the source order.
tub=np.loadtxt(Path(__file__).with_name('tu_berlin_reflectance.csv'),delimiter=';',skiprows=1,usecols=(0,7,24,12,16))
rho=np.array([np.interp(w,tub[:,0],tub[:,i]) for i in range(1,5)])
material=np.array([0,1,2,3,1,1],dtype=int)
assert np.all((rho>=0)&(rho<=1))
n=96; samples=512; K=24; rng=np.random.default_rng(20261226);grid=np.linspace(-2.9,2.9,n);xx,yy=np.meshgrid(grid,grid); initial=np.stack([xx.ravel(),yy.ravel(),np.zeros(n*n)],axis=1)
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
base=K+2; powers=base**np.arange(4,dtype=np.int64)
index=np.zeros(base**4,dtype=np.int32); entries=[np.zeros(3)]
for size in range(1,K+2):
 for seq in combinations_with_replacement(range(4),size):
  counts=np.bincount(seq,minlength=4); key=int(counts@powers)
  index[key]=len(entries);entries.append((np.prod(rho**counts[:,None],axis=0)*(light*weights))@cmf)
lut=np.array(entries)
# Two independent seeds; nested 256/512 subsets within each seed.
parts=np.zeros((2,2,K+1,n*n,3)); batch=64
for seed_index,seed in enumerate([20261226,20261227]):
 rng=np.random.default_rng(seed)
 for start in range(0,n*n,batch):
  end=min(start+batch,n*n);count=end-start;p=np.repeat(initial[start:end],samples,axis=0);N=len(p); ids=np.zeros(N,dtype=int);key=np.zeros(N,dtype=np.int64);alive=np.ones(N,dtype=bool)
  for depth in range(K+1):
   key+=powers[material[ids]];normal=normals[ids];v=lightpos-p;dist=np.linalg.norm(v,axis=1);direction=v/dist[:,None];cos=np.maximum(np.sum(normal*direction,axis=1),0);visible=~sphere_hit(p,direction,dist);weight=alive*cos*visible/(dist*dist)
   contrib=(lut[index[key]]*weight[:,None]).reshape(count,samples,3)
   parts[seed_index,0,depth,start:end]=contrib[:,:256].mean(axis=1)
   parts[seed_index,1,depth,start:end]=contrib.mean(axis=1)
   if depth==K:break
   u=rng.random(N);v=rng.random(N);rr=np.sqrt(u);phi=2*np.pi*v;tangent=np.cross(normal,np.array([0.,0.,1.]));vertical=np.linalg.norm(tangent,axis=1)<.1;tangent[vertical]=np.cross(normal[vertical],np.array([0.,1.,0.]));tangent/=np.linalg.norm(tangent,axis=1)[:,None];bitangent=np.cross(normal,tangent)
   direction=rr[:,None]*np.cos(phi)[:,None]*tangent+rr[:,None]*np.sin(phi)[:,None]*bitangent+np.sqrt(1-u)[:,None]*normal
   newids,distance=trace(p,direction);alive &= ~sphere_hit(p,direction,distance);p=p+direction*distance[:,None];ids=newids
 print('finished seed',seed,flush=True)
M=np.array([[3.2406,-1.5372,-.4986],[-.9689,1.8758,.0415],[.0557,-.204,1.057]])
def render(x):
 c=np.clip((x@M.T).reshape(n,n,3)*5,0,1);return np.where(c<=.0031308,12.92*c,1.055*c**(1/2.4)-.055)
sums=np.cumsum(parts,axis=2);combined=sums[:,1].mean(axis=0)
canvas=np.concatenate([render(combined[i]) for i in [0,12,24]],axis=1);pix=(255*np.clip(canvas,0,1)+.5).astype('uint8')
def ch(t,d):return struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d)&0xffffffff)
h,width,_=pix.shape;raw=b''.join(b'\0'+row.tobytes() for row in pix);out=Path(__file__).with_name('measured_surfaces.png');out.write_bytes(b'\x89PNG\r\n\x1a\n'+ch(b'IHDR',struct.pack('>IIBBBBB',width,h,8,2,0,0,0))+ch(b'IDAT',zlib.compress(raw,9))+ch(b'IEND',b''))
ci=np.argmin(np.linalg.norm(initial,axis=1));left=np.argmin(np.linalg.norm(initial-np.array([-2.3,0,0]),axis=1));right=np.argmin(np.linalg.norm(initial-np.array([2.3,0,0]),axis=1))
print('depth mean_Y center_Y left_X_over_Y right_Z_over_Y')
for depth in [0,4,8,12,16,20,24]:
 a=combined[depth];print(depth,*(f'{v:.8f}' for v in [a[:,1].mean(),a[ci,1],a[left,0]/a[left,1],a[right,2]/a[right,1]]))
for j,ns in enumerate([256,512]):
 a=sums[0,j,24];b=sums[1,j,24];print('independent',ns,'Y_image_difference_RMSE',f'{np.sqrt(np.mean((a[:,1]-b[:,1])**2)):.8f}')
for depth in [8,12,16,20]:
 a=combined[depth];b=combined[24];print('bounce_tail',depth,'mean_Y_deficit_pct',f'{100*(1-a[:,1].mean()/b[:,1].mean()):.6f}','XYZ_image_difference_norm_ratio',f'{np.linalg.norm(a-b)/np.linalg.norm(b):.8f}')
assert np.all(parts>=0) and np.isfinite(parts).all()
assert combined[0,ci,1]==0 and combined[1,ci,1]>0
assert np.all(np.diff(combined[:,:,1],axis=0)>=-1e-14)
print('assert: passed; image:',out)
