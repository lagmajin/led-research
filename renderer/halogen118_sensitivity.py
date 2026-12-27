"""Facet count and tilt sensitivity; common seeds, same material and flux."""
from pathlib import Path
import json,time
import numpy as np
import office_realistic
import mitsuba as mi
import halogen114 as h
import halogen116_fit as fit
import halogen117_trace as tracer
from halogen118_trace import trace_chunk

OUT=Path('renderer/output118-sensitivity');OUT.mkdir(exist_ok=True)
mi.set_variant('cuda_ad_spectral');ref,flux=fit.reference()
wave=np.arange(380.,731.);s=h.gamma_chart_spectrum(wave);cmf=np.loadtxt(h.ROOT.parent/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
phot=s*np.interp(wave,cmf[:,0],cmf[:,2]);rho=h.nist_al_reflectance(wave);den=np.trapezoid(phot,wave);weights=np.array([np.trapezoid(phot*rho**n,wave)/den for n in range(33)])
cases=[(24,0.),(24,2.5),(24,5.),(24,10.),(24,15.),(12,5.),(48,5.),(512,5.)];out=[]
for facets,tilt in cases:
 scene,mirror=tracer.build_scene(OUT/f'mesh-{facets}-{tilt:g}.ply',facets,tilt,.0065);curves=[];escapes=[];rem=[];quadrants=[];wall=[]
 for seed in (11851,11852,11853,11854):
  pos,direction=tracer.sample_rays(100000,seed,tilt);start=time.perf_counter();rays,depth,remaining=trace_chunk(scene,mirror,pos,direction);wall.append(time.perf_counter()-start)
  theta=np.rad2deg(np.arccos(np.clip(-rays[:,2],-1,1)));weight=weights[depth];hist=np.histogram(theta,bins=fit.ANGLES,weights=weight)[0];esc=weight.sum()/len(pos)
  curves.append(hist/fit.OMEGA/len(pos)*flux/esc);escapes.append(esc);rem.append(remaining)
  phi=np.arctan2(rays[:,1],rays[:,0]);m=(theta>=10)&(theta<20);edges=np.linspace(-np.pi,np.pi,5);quadrants.append([np.sum(weight[m&(phi>=lo)&(phi<hi)]) for lo,hi in zip(edges[:-1],edges[1:])])
 mean=np.mean(curves,axis=0);se=np.std(curves,axis=0,ddof=1)/2;q=np.sum(quadrants,axis=0);q=q/q.sum()
 row={'facets':facets,'tilt_deg':tilt,'full_rmse':fit.score(mean,ref,np.arange(36)),'odd_rmse':fit.score(mean,ref,np.arange(1,36,2)),'weighted_escape':float(np.mean(escapes)),'source_lm':float(flux/np.mean(escapes)),'quadrant_fraction_10_20deg':q.tolist(),'remaining_by_seed':rem,'trace_wall_s':wall};out.append(row)
 np.savetxt(OUT/f'profile-{facets}-{tilt:g}.csv',np.column_stack(((fit.ANGLES[:-1]+fit.ANGLES[1:])/2,mean,ref,se)),delimiter=',',header='theta_deg,model_cd,measured_cd,seed_stderr_cd',comments='')
 np.savez(OUT/f'samples-{facets}-{tilt:g}.npz',curves=np.asarray(curves),escapes=np.asarray(escapes),quadrants=np.asarray(quadrants))
 print(json.dumps(row),flush=True)
(OUT/'result.json').write_text(json.dumps({'rays_per_seed':100000,'seeds':[11851,11852,11853,11854],'results':out},indent=2))
