"""Paired forward trace: facet and tilt ablations, separate seeds and timings."""
from pathlib import Path
import argparse,json,time
import numpy as np
import office_realistic
import mitsuba as mi
import halogen117_trace as tracer
import halogen114 as h
import halogen116_fit as fit
import halogen118_trace

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'output117-compare';OUT.mkdir(exist_ok=True)
parser=argparse.ArgumentParser();parser.add_argument('--loop',choices=('legacy','symbolic'),default='legacy');args=parser.parse_args()
trace_chunk=tracer.trace_chunk if args.loop=='legacy' else halogen118_trace.trace_chunk
mi.set_variant('cuda_ad_spectral');ref,flux=fit.reference()
w=np.arange(380.,731.);source=h.gamma_chart_spectrum(w)
cmf=np.loadtxt(ROOT.parent/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
photo=source*np.interp(w,cmf[:,0],cmf[:,2]);rho=h.nist_al_reflectance(w);normal=np.trapezoid(photo,w)
weights=np.array([np.trapezoid(photo*rho**n,w)/normal for n in range(33)])
conditions=[('round_straight',512,0.),('facet_straight',24,0.),('round_tilt',512,5.),('facet_tilt',24,5.)]
scenes={};timings={};data={};N=200000
for name,n,tilt in conditions:
 start=time.perf_counter();scenes[name]=tracer.build_scene(OUT/f'{name}.ply',n,tilt,.0065);timings[name]={'setup_s':time.perf_counter()-start,'runs':[]};data[name]=[]
 # Warm-up excludes the first shader compilation from per-seed measurements.
 pos,direction=tracer.sample_rays(5000,11740,tilt);trace_chunk(*scenes[name],pos,direction)
for run,seed in enumerate(range(11751,11755)):
 # Rotate order to limit a systematic warm-up or GPU-clock ordering effect.
 ordered=conditions[run:]+conditions[:run]
 for name,n,tilt in ordered:
  start=time.perf_counter();pos,direction=tracer.sample_rays(N,seed,tilt);sample_s=time.perf_counter()-start
  start=time.perf_counter();rays,depth,remaining=trace_chunk(*scenes[name],pos,direction);trace_s=time.perf_counter()-start
  theta=np.rad2deg(np.arccos(np.clip(-rays[:,2],-1,1)));weight=weights[depth]
  hist=np.histogram(theta,bins=fit.ANGLES,weights=weight)[0];escape=weight.sum()/N
  model=hist/fit.OMEGA/N*(flux/escape)
  phi=np.arctan2(rays[:,1],rays[:,0]);within=(theta>=10)&(theta<20)
  quadrants=np.array([np.sum(weight[within & (phi>=lo) & (phi<hi)]) for lo,hi in zip(np.linspace(-np.pi,np.pi,5)[:-1],np.linspace(-np.pi,np.pi,5)[1:])])
  data[name].append({'seed':seed,'model':model,'escape':escape,'remaining':remaining,'quadrants':quadrants})
  timings[name]['runs'].append({'seed':seed,'sample_cpu_s':sample_s,'trace_wall_s':trace_s})
  print('run',name,seed,'escape',escape,'trace_wall_s',trace_s,'remaining',remaining,flush=True)
results={}
for name,n,tilt in conditions:
 rows=data[name];curves=np.array([x['model'] for x in rows]);mean=curves.mean(0);se=curves.std(0,ddof=1)/2;escape=float(np.mean([x['escape'] for x in rows]));q=np.sum([x['quadrants'] for x in rows],axis=0)
 np.savetxt(OUT/f'{name}.csv',np.column_stack(((fit.ANGLES[:-1]+fit.ANGLES[1:])/2,mean,ref,se)),delimiter=',',header='theta_deg,model_cd,measured_cd,seed_stderr_cd',comments='')
 results[name]={'facets':n,'tilt_deg':tilt,'weighted_escape':escape,'source_lm':float(flux/escape),'full_rmse':fit.score(mean,ref,np.arange(36)),'odd_rmse':fit.score(mean,ref,np.arange(1,36,2)),'remaining_by_seed':[int(x['remaining']) for x in rows],'quadrant_fraction_10_20deg':(q/q.sum()).tolist(),'trace_median_s':float(np.median([x['trace_wall_s'] for x in timings[name]['runs']])),'sample_cpu_median_s':float(np.median([x['sample_cpu_s'] for x in timings[name]['runs']]))}
 print('result',name,json.dumps(results[name]),flush=True)
(OUT/'result.json').write_text(json.dumps({'rays_per_seed':N,'seeds':[11751,11752,11753,11754],'measurement':'GPU ray intersection and CPU transfer wall clock; warmed each scene','results':results,'timings':timings},indent=2),encoding='utf8')
