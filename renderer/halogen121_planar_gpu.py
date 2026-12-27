"""FHD GPU refractive connection vs hemisphere sampling for one path class.

Diffuse image plane -> air -> infinite planar glass -> air -> area emitter.
Only primary transmission. No blockers, internal reflection, dispersion,
other light transport, camera-side glass, or measured lamp. Not BDPT.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
import office_realistic
import mitsuba as mi
import drjit as dr
from eye import encode,write_png

p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=1080);p.add_argument('--passes',type=int,default=4);p.add_argument('--output',type=Path,default=Path('renderer/output121-planar'));a=p.parse_args()
assert a.width>0 and a.height>0 and a.passes>=4 and a.passes%4==0
mi.set_variant('cuda_ad_rgb');a.output.mkdir(parents=True,exist_ok=True);N=a.width*a.height
n=1.46;H=2.;thick=.2;side=.6;albedo=.6
def sample(mode,seed):
 lane=dr.arange(mi.UInt32,N);rx=(mi.Float(lane%a.width)+.5)/a.width*2-1;ry=(mi.Float(lane//a.width)+.5)/a.height*2-1
 rng=mi.PCG32(size=N,initstate=mi.UInt64(seed),initseq=mi.UInt64(lane)+mi.UInt64(0x9e3779b9))
 u=rng.next_float32();v=rng.next_float32()
 if mode=='connection':
  dx=.5+(u-.5)*side-rx;dy=(v-.5)*side-ry;r=dr.sqrt(dx*dx+dy*dy)
  lo=dr.zeros(mi.Float,N);hi=dr.full(mi.Float,np.pi/2-1e-6,N);it=dr.zeros(mi.UInt32,N)
  def cond(lo,hi,it):return it<26
  def body(lo,hi,it):
   mid=(lo+hi)*.5;s=dr.sin(mid);ct=dr.sqrt(1-(s/n)**2)
   dist=H*dr.tan(mid)+thick*(s/n)/ct;return dr.select(dist<r,mid,lo),dr.select(dist<r,hi,mid),it+1
  lo,hi,it=dr.while_loop((lo,hi,it),cond,body,mode='symbolic',max_iterations=26)
  theta=(lo+hi)*.5;c=dr.cos(theta);s=dr.sin(theta);ct=dr.sqrt(1-(s/n)**2)
  deriv=H/(c*c)+thick*c/(n*ct**3)
  jac=dr.select(r>1e-7,s/(dr.maximum(r,1e-7)*deriv),1/(H+thick/n)**2)
 else:
  c=u;s=dr.sqrt(dr.maximum(0,1-c*c));ct=dr.sqrt(1-(s/n)**2);phi=2*np.pi*v
  radius=H*s/dr.maximum(c,1e-12)+thick*s/n/ct;ex=rx+radius*dr.cos(phi);ey=ry+radius*dr.sin(phi)
  hit=(dr.abs(ex-.5)<=side/2)&(dr.abs(ey)<=side/2)
 rs=((c-n*ct)/(c+n*ct))**2;rp=((n*c-ct)/(n*c+ct))**2;T=.5*((1-rs)**2+(1-rp)**2)
 value=albedo/np.pi*c*T*jac*side**2 if mode=='connection' else dr.select(hit,2*albedo*c*T,0.)
 dr.eval(value);return np.asarray(value).reshape(a.height,a.width).copy()
data={};all_frames={'connection':[],'hemisphere':[]};all_times={'connection':[],'hemisphere':[]}
for i in range(a.passes):
 for mode in (('connection','hemisphere') if i%2==0 else ('hemisphere','connection')):
  start=time.perf_counter();arr=sample(mode,12141+i);elapsed=time.perf_counter()-start
  assert np.isfinite(arr).all();all_frames[mode].append(arr);all_times[mode].append(elapsed);print(mode,i,elapsed,float(arr.mean()),flush=True)
for mode in ('connection','hemisphere'):
 frames=all_frames[mode];times=all_times[mode]
 mean=np.mean(np.stack(frames),axis=0,dtype=np.float64).astype('float32');np.save(a.output/f'{mode}.npy',mean)
 rgb=np.repeat(mean[:,:,None],3,axis=2);write_png(a.output/f'{mode}.png',encode(rgb,20.))
 groups=[np.mean(np.stack(part),axis=0,dtype=np.float64) for part in np.array_split(frames,4)]
 noise=np.sqrt(np.mean(((((groups[0]+groups[1])-(groups[2]+groups[3]))/2)**2)/4))
 data[mode]={'times_s':times,'mean':float(mean.mean()),'split_noise_rms':float(noise),'zero_pixels':int(np.count_nonzero(mean==0))}
result={'width':a.width,'height':a.height,'spp':a.passes,'results':data,'warning':'Only direct primary transmission across infinite parallel slab; no internal reflection, blockers, other light paths, or actual lamp. Not BDPT.'}
(a.output/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result),flush=True)
