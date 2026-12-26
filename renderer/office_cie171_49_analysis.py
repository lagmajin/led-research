"""Aggregate independent runs; compare 49 reported bands and RADIANCE."""
from pathlib import Path
import argparse,csv,numpy as np
root=Path(__file__).resolve().parent;p=argparse.ArgumentParser();p.add_argument('--save',type=Path);a=p.parse_args()
def read(name):return np.load(root/name/'comparison.npz')

def group(prefix):
 return [read(prefix),read(prefix+'-seed2'),read(prefix+'-seed3'),read(prefix+'-seed4')]
M=group('output-cie171-49-measured-1m');R=group('output-cie171-49-measured-reverse-1m');J=group('output-cie171-49-isotropic-1m');A,B=M[:2]
with (root.parent/'experiments/simulation/73-cie171-49/measurement_bands.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
lo=np.array([float(r['lower_lx']) for r in rows]);hi=np.array([float(r['upper_lx']) for r in rows]);reference=(lo+hi)/2;rad=np.array([float(r['published_radiance_lx']) for r in rows])
for z in M+R+J:assert np.array_equal(z['measurement_low'],lo) and np.array_equal(z['measurement_high'],hi) and z['samples']==1048576
m=np.mean([z['predicted'] for z in M],axis=0);plus=np.mean([z['predicted'] for z in R],axis=0);iso=np.mean([z['predicted'] for z in J],axis=0);se=np.sqrt(sum(z['mc_stderr']**2 for z in M))/4
print('reference_band_midpoints mean_lx',f'{reference.mean():.9f}','published_radiance_mean_lx',f'{rad.mean():.9f}')
for name,x in [('measured_C90_minusX',m),('measured_C90_plusX',plus),('isotropic',iso)]:
 diff=x-reference
 print(f'{name} predicted_mean_lx {x.mean():.9f} midpoint_rmse_lx {np.sqrt(np.mean(diff*diff)):.9f} midpoint_mean_bias_percent {100*diff.mean()/reference.mean():.9f} within_reported_band {np.sum((x>=lo)&(x<=hi))}/49')
 print(f'{name} vs_published_RADIANCE_rmse_lx {np.sqrt(np.mean((x-rad)**2)):.9f} max_abs_error_to_midpoint_lx {np.max(np.abs(diff)):.9f}')
print(f'independent_seed_difference_rmse_lx {np.sqrt(np.mean((A["predicted"]-B["predicted"])**2)):.9f} combined_mc_stderr_median_lx {np.median(se):.9f} combined_mc_stderr_max_lx {np.max(se):.9f}')
paired=np.array([r['predicted']-q['predicted'] for r,q in zip(R,M)]);paired_se=paired.std(axis=0,ddof=1)/2
print(f'orientation_paired_se_median_lx {np.median(paired_se):.9f} orientation_paired_se_max_lx {np.max(paired_se):.9f}')
print(f'orientation_mean_delta_lx {(plus-m).mean():.9f} orientation_rms_delta_lx {np.sqrt(np.mean((plus-m)**2)):.9f} orientation_max_delta_lx {np.max(np.abs(plus-m)):.9f}')
print('49 published measurement-band midpoints are rounded estimates; RADIANCE numbers are another simulation, not measured values')
if a.save:
 a.save.parent.mkdir(parents=True,exist_ok=True)
 with a.save.open('w',encoding='utf-8',newline='') as f:
  writer=csv.writer(f);writer.writerow(['position','sensor','measured_band_low_lx','measured_band_high_lx','published_radiance_lx','measured_profile_lx','mc_stderr_lx','reverse_azimuth_lx','isotropic_lx','direct_measured_lx']+[f'measured_seed{i}_lx' for i in range(1,5)]+[f'measured_seed{i}_stderr_lx' for i in range(1,5)]+[f'reverse_seed{i}_lx' for i in range(1,5)]+[f'isotropic_seed{i}_lx' for i in range(1,5)])
  for i,r in enumerate(rows):writer.writerow([r['position'],r['sensor'],r['lower_lx'],r['upper_lx'],r['published_radiance_lx'],f'{m[i]:.9f}',f'{se[i]:.9f}',f'{plus[i]:.9f}',f'{iso[i]:.9f}',f"{M[0]['direct'][i]:.9f}"]+[f"{z['predicted'][i]:.9f}" for z in M]+[f"{z['mc_stderr'][i]:.9f}" for z in M]+[f"{z['predicted'][i]:.9f}" for z in R]+[f"{z['predicted'][i]:.9f}" for z in J])
 print('saved',a.save)
