"""Bent lead and refractive shell ablation under paired initial photon samples."""
from pathlib import Path
import argparse,json,time
import numpy as np
import office_realistic
import mitsuba as mi
import halogen114 as h
import halogen116_fit as fit
import halogen117_trace as source
import halogen119_trace as table
import halogen119_pcg as pcg

p=argparse.ArgumentParser();p.add_argument('--rays',type=int,default=100000);p.add_argument('--seeds',type=int,default=4);p.add_argument('--events',type=int,default=128);p.add_argument('--backend',choices=('table','pcg'),default='table');p.add_argument('--output',type=Path,default=Path('renderer/output119-compare'));a=p.parse_args()
if a.rays<1 or a.seeds<2 or a.events<1:p.error('invalid count')
a.output.mkdir(parents=True,exist_ok=True);mi.set_variant('cuda_ad_spectral');ref,flux=fit.reference()
w=np.arange(380.,731.);sp=h.gamma_chart_spectrum(w);cmf=np.loadtxt(h.ROOT.parent/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
phot=sp*np.interp(w,cmf[:,0],cmf[:,2]);rho=h.nist_al_reflectance(w);den=np.trapezoid(phot,w);weights=np.array([np.trapezoid(phot*rho**i,w)/den for i in range(a.events+1)])
runner=table.trace_chunk if a.backend=='table' else pcg.trace_chunk
cases=[('bare',False,False),('lead',True,False),('glass',False,True),('both',True,True)];results={}
for name,leads,glass in cases:
 scene,mirror,capsule=table.build_scene(a.output/name,24,5.,.0065,leads,glass)
 models=[];escapes=[];unfinished=[];times=[];glasscounts=[]
 for seed in range(11951,11951+a.seeds):
  pos,direction=source.sample_rays(a.rays,seed,5.);start=time.perf_counter();rays,md,gd,left=runner(scene,mirror,capsule,pos,direction,seed+10000,a.events);times.append(time.perf_counter()-start)
  angle=np.rad2deg(np.arccos(np.clip(-rays[:,2],-1,1)));weight=weights[md];hist=np.histogram(angle,bins=fit.ANGLES,weights=weight)[0];escape=weight.sum()/a.rays
  models.append(hist/fit.OMEGA/a.rays*(flux/escape));escapes.append(escape);unfinished.append(left);glasscounts.append(float(gd.mean()) if len(gd) else 0.)
  print('sample',name,seed,'escape',escape,'remaining',left,'trace_wall_s',times[-1],flush=True)
 mean=np.mean(models,axis=0);se=np.std(models,axis=0,ddof=1)/np.sqrt(a.seeds);e=float(np.mean(escapes))
 item={'leads':leads,'glass':glass,'weighted_escape':e,'expected_output_lm_at_fixed_source':234.92463621319428*e,'source_lm_to_match_measured_forward_flux':flux/e,'full_rmse':fit.score(mean,ref,np.arange(36)),'odd_rmse':fit.score(mean,ref,np.arange(1,36,2)),'remaining_by_seed':unfinished,'trace_wall_s':times,'glass_interactions_mean_on_escaped':float(np.mean(glasscounts))};results[name]=item
 np.savetxt(a.output/f'{name}.csv',np.column_stack(((fit.ANGLES[:-1]+fit.ANGLES[1:])/2,mean,ref,se)),delimiter=',',header='theta_deg,model_cd,measured_cd,seed_stderr_cd',comments='')
 print('result',name,json.dumps(item),flush=True)
(a.output/'result.json').write_text(json.dumps({'rays_per_seed':a.rays,'seeds':a.seeds,'events':a.events,'backend':a.backend,'measured_forward_flux_lm':flux,'results':results},indent=2),encoding='utf8')
