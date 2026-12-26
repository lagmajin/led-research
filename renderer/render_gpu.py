"""CUDA spectral path tracer for the validated AcuVivid room (requires CuPy)."""
from pathlib import Path
import argparse,time
import numpy as np
import cupy as cp
import measured_brdf,photometry
from eye import apply_glare,write_png,encode,write_viewer
root=Path(__file__).resolve().parent.parent
p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=1080);p.add_argument('--samples',type=int,default=128);p.add_argument('--bounces',type=int,default=48);p.add_argument('--seed',type=int,default=650);p.add_argument('--output',type=Path,default=root/'renderer/output-gpu');p.add_argument('--exposure',type=float,default=8.);p.add_argument('--roulette-start',type=int,default=12);p.add_argument('--roulette-prob',type=float,default=.8);p.add_argument('--tail-after',type=int,default=48);p.add_argument('--save-tail',action='store_true');p.add_argument('--no-jitter',action='store_true');args=p.parse_args()
if min(args.width,args.height,args.samples)<1 or not 0<=args.bounces<=160 or not 0<args.roulette_prob<=1 or args.roulette_start<0 or args.tail_after<0 or args.seed<0: p.error('invalid dimensions, samples, bounces, seed or roulette')
ies=photometry.IESFullTypeC(root/'renderer/local-data/acuvivid.ies')
if not (ies.quarter and np.allclose(ies.vertical,np.arange(361)*.5) and np.allclose(ies.horizontal,np.arange(5)*22.5)):p.error('unexpected AcuVivid angular grid')
scale,_=photometry.area_scale(ies.shape)
src=np.loadtxt(root/'renderer/local-data/acuvivid.csv',delimiter=',');sel=(src[:,0]>=380)&(src[:,0]<=780);w=src[sel,0];spd=src[sel,1]
cmfdata=np.loadtxt(root/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',');cmf=np.stack([np.interp(w,cmfdata[:,0],cmfdata[:,i]) for i in (1,2,3)],axis=1)
q=np.empty(len(w));q[1:-1]=(w[2:]-w[:-2])/2;q[0]=(w[1]-w[0])/2;q[-1]=(w[-1]-w[-2])/2;spd/=np.sum(spd*cmf[:,1]*q)
mask=(w>=400)&(w<=750);wave=w[mask];weights=spd[mask]*q[mask];cdf=np.cumsum(weights)/weights.sum();cdf[-1]=1.;xyz=cmf[mask]*weights.sum()
tub=np.loadtxt(root/'experiments/simulation/58-measured-surfaces/tu_berlin_reflectance.csv',delimiter=';',skiprows=1,usecols=(0,7,24,12,16));rho=np.array([np.interp(wave,tub[:,0],tub[:,i]) for i in range(1,5)])
material=measured_brdf.MeasuredBRDF(root/'experiments/simulation/64-measured-spectral-brdf/render_light_blue.csv');il=np.clip(np.searchsorted(material.wave,wave,side='right')-1,0,len(material.wave)-2).astype(np.int32);fw=(wave-material.wave[il])/(material.wave[il+1]-material.wave[il])
dev=lambda a:cp.asarray(np.ascontiguousarray(a,dtype=np.float32));t=time.perf_counter();kernel_src=(root/'renderer/gpu_kernel.cu').read_text(encoding='utf8');kernel_src=('#define COLLECT_TAIL\n' if args.save_tail else '')+kernel_src;kernel=cp.RawKernel(kernel_src,'render',options=('--std=c++11',));out=cp.empty((args.height,args.width,3),dtype=cp.float32);tail=cp.empty_like(out) if args.save_tail else cp.empty((1,),dtype=cp.float32)
inputs=[dev(ies.values),dev(material.table),dev(cdf),dev(xyz),dev(rho),cp.asarray(il),dev(fw)]
cp.cuda.Stream.null.synchronize();start=time.perf_counter();total=args.width*args.height;tile=8192;last=start
for offset in range(0,total,tile):
 end=min(offset+tile,total)
 kernel(((end-offset+127)//128,),(128,), (out,tail,np.int32(args.tail_after),np.int32(args.width),np.int32(args.height),np.int32(args.samples),np.int32(args.bounces),np.uint32(args.seed),np.float32(.29845),np.float32(.0127),inputs[0],np.int32(len(ies.vertical)),np.int32(len(ies.horizontal)),np.float32(ies.maximum),np.float32(scale),inputs[1],np.int32(len(material.wave)),inputs[2],inputs[3],inputs[4],inputs[5],inputs[6],np.int32(len(wave)),np.int32(args.roulette_start),np.float32(args.roulette_prob),np.int32(not args.no_jitter),np.int32(offset),np.int32(end)))
 if time.perf_counter()-last>15:
  cp.cuda.Stream.null.synchronize();print('progress',round(100*end/total,1),'percent',flush=True);last=time.perf_counter()
cp.cuda.Stream.null.synchronize();elapsed=time.perf_counter()-start;img=cp.asnumpy(out);assert np.isfinite(img).all() and np.all(img>=0)
print('gpu',cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),'render_seconds',f'{elapsed:.3f}','XYZmean',img.mean(axis=(0,1)),'roulette',args.roulette_start,args.roulette_prob,flush=True)
M=np.array([[3.2406,-1.5372,-.4986],[-.9689,1.8758,.0415],[.0557,-.204,1.057]],np.float32);linear=img@M.T;args.output.mkdir(parents=True,exist_ok=True);np.save(args.output/'room_xyz.npy',img)
if args.save_tail:
 tailimg=cp.asnumpy(tail);assert np.isfinite(tailimg).all() and np.all(tailimg>=0);np.save(args.output/'tail_xyz.npy',tailimg);print('tail_after',args.tail_after,'tail_XYZmean',tailimg.mean(axis=(0,1)),flush=True)
np.save(args.output/'room_linear.npy',linear);base=np.maximum(linear,0);write_png(args.output/'eye_glare_off.png',encode(base,args.exposure));scattered=apply_glare(base);write_png(args.output/'eye_glare_on.png',encode(scattered,args.exposure));write_viewer(args.output/'viewer.html')
viewer=args.output/'viewer.html';html=viewer.read_text(encoding='utf8');html=html.replace('</p><script>', '</p><p>材質の公開データには未解決の差があり、実物との一致は未検証です。</p><script>');viewer.write_text(html,encoding='utf8')
print('output',args.output.resolve(),flush=True)
