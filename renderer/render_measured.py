from pathlib import Path
import argparse
from eye import apply_glare, write_png, encode, write_viewer
import area
import photometry
import material as bsdf
import ward
import measured_brdf
import numpy as np, struct, zlib
from itertools import combinations_with_replacement
root=Path(__file__).resolve().parent.parent / 'experiments'
parser=argparse.ArgumentParser(description='分光の室内レンダラー')
parser.add_argument('--width',type=int,default=384);parser.add_argument('--height',type=int,default=288)
parser.add_argument('--samples',type=int,default=256);parser.add_argument('--bounces',type=int,default=6)
parser.add_argument('--brdf-interpolation',choices=['idw','nearest'],default='idw')
parser.add_argument('--spd-file',type=Path,help='2列 CSV: wavelength nm, relative spectral power')
parser.add_argument('--save-depths',action='store_true',help='反射深さ別 XYZ を保存')
parser.add_argument('--seed',type=int,default=20261226);parser.add_argument('--profile',type=Path,help='対応する EULUMDAT ファイル')
parser.add_argument('--glare',choices=['on','off','both'],default='both');parser.add_argument('--gloss',type=float,default=.04)
parser.add_argument('--material',choices=['measured'],default='measured');parser.add_argument('--roughness',type=float,default=.4)
parser.add_argument('--light',choices=['area','point'],default=None);parser.add_argument('--light-length',type=float,default=1.2);parser.add_argument('--light-width',type=float,default=.15)
parser.add_argument('--exposure',type=float,default=8.);parser.add_argument('--output',type=Path,default=root.parent/'renderer'/'output')
args=parser.parse_args()
if args.light is None: args.light = 'point' if args.profile else 'area'
if min(args.width,args.height,args.samples)<1 or args.seed<0 or not 0<=args.bounces<=160 or not 0<=args.gloss<=1 or not np.isfinite(args.exposure) or args.exposure<=0: parser.error('画像寸法・標本数・露出は正、反射回数は 0–160、光沢は 0–1 にしてください')
if not np.isfinite(args.light_length) or not np.isfinite(args.light_width) or args.light_length<=0 or args.light_width<=0 or args.light_length>5.8 or args.light_width>5.8: parser.error('発光面の長さ・幅は 0 より大きく 5.8 以下にしてください')
if not .05<=args.roughness<=1: parser.error('粗さは 0.05–1 にしてください')
here=args.output;here.mkdir(parents=True,exist_ok=True)
if args.material!='measured': parser.error('use renderer/render.py for other materials')
if args.spd_file:
 src=np.loadtxt(args.spd_file,delimiter=',',comments='#',ndmin=2)
 if src.shape[1]!=2 or len(src)<2 or not np.isfinite(src).all() or np.any(src[:,1]<0) or np.any(np.diff(src[:,0])<=0) or src[:,0][0]>400 or src[:,0][-1]<750: parser.error('SPD は波長 nm と非負値の2列で、昇順かつ 400–750 nm を含めてください')
 s=(src[:,0]>=380)&(src[:,0]<=780);w=src[s,0];spd=src[s,1]
else:
 src=np.loadtxt(root/'fluorescent/52-measured-temperature-spd/osram_18w_840_temperature.csv',delimiter=',',skiprows=1);s=(src[:,0]>=380)&(src[:,0]<=780);w=src[s,0];spd=src[s,4]
if len(w)<2 or np.sum(spd)<=0: parser.error('有効な SPD サンプルが不足しています')
cmfdata=np.loadtxt(root/'simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',');cmf=np.stack([np.interp(w,cmfdata[:,0],cmfdata[:,i]) for i in (1,2,3)],axis=1)
q=np.empty(len(w));q[1:-1]=(w[2:]-w[:-2])/2;q[0]=(w[1]-w[0])/2;q[-1]=(w[-1]-w[-2])/2
photopic=np.sum(spd*cmf[:,1]*q)
if not np.isfinite(photopic) or photopic<=0: parser.error('SPD の視感度重み付き積分は正にしてください')
spd/=photopic
tub=np.loadtxt(root/'simulation/58-measured-surfaces/tu_berlin_reflectance.csv',delimiter=';',skiprows=1,usecols=(0,7,24,12,16));rho=np.array([np.interp(w,tub[:,0],tub[:,i]) for i in range(1,5)])
if args.material=='ward':
 # Ward's varnished plywood measurements were achromatic. Use the independent
 # measured cherry spectrum only for color, normalized to the fitted diffuse Y.
 source_y=spd*q*cmf[:,1];factor=ward.RHO_D/np.sum(source_y*rho[0]);rho[0]*=factor
 if np.max(rho[0])>1:parser.error('床のスペクトル補正が 1 を超えます')
 print('ward diffuse_spectrum_factor',f'{factor:.9f}','Ward 1992 fitted varnished plywood')
mat=np.array([0,1,2,3,1,1,1,1])
# The default is isotropic for point sources and Lambertian for area sources.
if args.profile is None:
 def ies(v): return np.ones(len(v))
else:
 try:
  photometric=(photometry.IESFullTypeC(args.profile) if args.profile.suffix.lower()=='.ies' else photometry.Eulumdat(args.profile));ies=photometric.shape
 except (OSError,ValueError,IndexError) as exc:
  parser.error('この配光形式を読めません: '+str(exc))
cos_cap=np.cos(np.radians(85.));profile_scale=4.0
if args.light=='area' and args.profile is not None:
 try: profile_scale,integrated=photometry.area_scale(ies)
 except ValueError as exc: parser.error(str(exc))
 print('area_profile flux_integral',f'{integrated:.9f}','scale',f'{profile_scale:.9f}','cutoff_deg 85')
W,H=args.width,args.height;S=args.samples;K=args.bounces;rng=np.random.default_rng(args.seed);L=np.array([0.,0.,3.99 if args.light=="area" else 3.85]);C=np.array([0.,0.,.65]);R=.65
norms=np.array([[0,0,1],[0,0,-1],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]],float)
def sphere(p,d):
 oc=p-C;b=np.sum(oc*d,axis=1);h=b*b-np.sum(oc*oc,axis=1)+R*R;t=-b-np.sqrt(np.maximum(h,0));return np.where((h>=0)&(t>1e-5),t,np.inf)
def hit(p,d):
 ts=np.full((len(p),6),np.inf)
 for k,(ax,plane,sign) in enumerate([(2,0,-1),(2,4,1),(0,-3,-1),(0,3,1),(1,-3,-1),(1,3,1)]):
  good=d[:,ax]*sign>1e-12;ts[good,k]=(plane-p[good,ax])/d[good,ax]
 ts[ts<1e-5]=np.inf;idx=ts.argmin(axis=1);dist=ts[np.arange(len(p)),idx];sp=sphere(p,d);obj=sp<dist;dist=np.minimum(dist,sp);idx[obj]=6
 if args.light=='area':
  lt=area.intersection(p,d,L,args.light_length,args.light_width);source=lt<dist;idx[source]=7;dist=np.minimum(dist,lt)
 pos=p+d*dist[:,None];normal=norms[np.minimum(idx,5)].copy();normal[obj & (idx==6)]=(pos[obj & (idx==6)]-C)/R;normal[idx==7]=[0,0,-1]
 return pos,normal,idx
# Sample wavelengths from the measured source radiant spectrum, restricted to
# the 400–750 nm range where the selected measured BRDF is available.
mask=(w>=400)&(w<=750); support=np.flatnonzero(mask);weights=spd[support]*q[support]
weight_sum=weights.sum()
if not np.isfinite(weight_sum) or weight_sum<=0: parser.error('SPD は 400–750 nm の範囲に正の値が必要です')
probabilities=weights/weight_sum
spectral=measured_brdf.MeasuredBRDF(root/'simulation/64-measured-spectral-brdf/render_light_blue.csv',method=args.brdf_interpolation)
print('photopic_fraction_retained',float(np.sum(spd[mask]*q[mask]*cmf[mask,1])))

def local(v,n):
 tangent=np.cross(n,[0.,0.,1.]);bad=np.linalg.norm(tangent,axis=1)<.01
 tangent[bad]=np.cross(n[bad],[0.,1.,0.]);tangent/=np.linalg.norm(tangent,axis=1)[:,None]
 bt=np.cross(n,tangent)
 return np.stack([np.sum(v*tangent,axis=1),np.sum(v*bt,axis=1),np.sum(v*n,axis=1)],axis=1)
cam=np.array([0.,-7.,3.2]);target=np.array([0.,0.,1.45]);forward=target-cam;forward/=np.linalg.norm(forward);right=np.cross(forward,[0,0,1.]);right/=np.linalg.norm(right);up=np.cross(right,forward)
x,y=np.meshgrid((np.arange(W)+.5-W/2)/(H/2),(H/2-(np.arange(H)+.5))/(H/2));direction=forward+x[...,None]*right*.62+y[...,None]*up*.62;direction/=np.linalg.norm(direction,axis=2)[...,None];dirs=direction.reshape(-1,3);total=W*H
out=np.zeros((K+1,total,3)); floor_hits=sphere_hits=0;batch=64; spec=args.gloss; exponent=80
for start in range(0,total,batch):
 end=min(total,start+batch);count=end-start;d=np.repeat(dirs[start:end],S,axis=0)
 # Camera sees the box through a removed front wall; transport retains that wall.
 entry=(-3-cam[1])/d[:,1]; opening=cam+entry[:,None]*d
 alive=(entry>0)&(np.abs(opening[:,0])<3)&(opening[:,2]>0)&(opening[:,2]<4)
 d[~alive]=forward;p=np.broadcast_to(cam,(len(d),3));p,n,ids=hit(p,d);wo=-d;through=np.ones(len(d));wave_index=rng.choice(support,size=len(d),p=probabilities);wave=w[wave_index];xyz=cmf[wave_index]*weight_sum
 if start==0: assert np.isfinite(p).all()
 if args.light=='area':
  # Direct camera paths see emission; secondary paths reaching the emitter are
  # terminated because next-event estimation already accounts for them.
  seen=alive & (ids==7)
  if args.profile is None: emission=area.radiance(args.light_length,args.light_width)
  else:
   to_light=-wo;mu=np.maximum(to_light[:,2],0)
   emission=profile_scale*ies(to_light)/(args.light_length*args.light_width*np.maximum(mu,cos_cap))
  out[0,start:end]+=(seen[:,None]*xyz*np.asarray(emission)[...,None] if np.ndim(emission) else seen[:,None]*xyz*emission).reshape(count,S,3).mean(axis=1)
  alive &= ids!=7
 floor_hits+=np.count_nonzero((ids==0)&alive);sphere_hits+=np.count_nonzero((ids==6)&alive)
 for depth in range(K+1):
  light_points=area.sample(rng,len(p),L,args.light_length,args.light_width) if args.light=='area' else L
  vl=light_points-p;distance=np.linalg.norm(vl,axis=1);wi=vl/distance[:,None];cost=np.maximum(np.sum(n*wi,axis=1),0);vis=sphere(p+1e-5*n,wi)>=distance-1e-5
  if args.light=='area':
   mu=np.maximum(wi[:,2],0)
   strength=4*mu if args.profile is None else photometry.area_strength(ies,wi,profile_scale)
  else:
   strength=ies(wi)
  direct=alive*through*vis*cost*strength/(distance*distance);isfloor=ids==0
  measured=(ids==0)|(ids==2)
  f=rho[mat[ids],wave_index]/np.pi
  if np.any(measured): f[measured]=spectral.evaluate(local(wo[measured],n[measured]),local(wi[measured],n[measured]),wave[measured])
  out[depth,start:end]+=(xyz*(direct*f)[:,None]).reshape(count,S,3).mean(axis=1)
  if depth==K:break
  u=rng.random(len(d));v=rng.random(len(d))
  tangent=np.cross(n,[0.,0.,1.]);bad=np.linalg.norm(tangent,axis=1)<.01;tangent[bad]=np.cross(n[bad],[0.,1.,0.]);tangent/=np.linalg.norm(tangent,axis=1)[:,None];bt=np.cross(n,tangent)
  ca=np.sqrt(1-u);sa=np.sqrt(u);phi=2*np.pi*v
  d=ca[:,None]*n+sa[:,None]*(np.cos(phi)[:,None]*tangent+np.sin(phi)[:,None]*bt)
  f=rho[mat[ids],wave_index]/np.pi
  if np.any(measured): f[measured]=spectral.evaluate(local(wo[measured],n[measured]),local(d[measured],n[measured]),wave[measured])
  through*=f*np.pi
  p,n,ids=hit(p+1e-5*n,d);alive &= ids!=7;wo=-d
print('visible primary floor rays',floor_hits,'sphere rays',sphere_hits,'profile',str(args.profile) if args.profile else 'isotropic')
if args.save_depths: np.save(here/'depth_xyz.npy',out.reshape(K+1,H,W,3))
cum=np.cumsum(out,axis=0)
print('depth mean_Y',[(k,float(cum[k,:,1].mean())) for k in sorted(set([0,min(1,K),K]))])
assert np.isfinite(out).all() and np.all(out>=0)
assert np.all(cum[K]>=cum[0]-1e-14)
M=np.array([[3.2406,-1.5372,-.4986],[-.9689,1.8758,.0415],[.0557,-.204,1.057]])
linear=(cum[K]@M.T).reshape(H,W,3)
direct_linear=(cum[0]@M.T).reshape(H,W,3)
np.save(here/'room_direct_linear.npy',direct_linear)
write_png(here/'direct_only.png',encode(np.maximum(direct_linear,0),args.exposure))
np.save(here/'room_linear.npy',linear)
base=np.maximum(linear,0)
if args.glare in ('off','both'): write_png(here/'eye_glare_off.png',encode(base,args.exposure))
scattered=apply_glare(base) if args.glare in ('on','both') else None
if scattered is not None: write_png(here/'eye_glare_on.png',encode(scattered,args.exposure))
if args.glare=='both':
 write_png(here/'eye_glare_compare.png',np.concatenate([encode(base,args.exposure),encode(scattered,args.exposure)],axis=1))
 write_viewer(here/'viewer.html')
print('output',here.resolve(),'assert: passed')
