from pathlib import Path
import csv,numpy as np
root=Path(__file__).resolve().parent.parent
with (root/'experiments/simulation/64-measured-spectral-brdf/render_light_blue.csv').open(encoding='utf8',newline='') as f:r=csv.DictReader(f);cols=r.fieldnames;rows=list(r)
w=np.array([float(k[1:]) for k in cols[5:]]);f=np.array([[float(r[c]) for c in cols[5:]] for r in rows]);solar=np.loadtxt(root/'renderer/local-data/astmg173.csv',delimiter=',',skiprows=2);inband=(solar[:,0]>=400)&(solar[:,0]<=1030);sw=solar[inband,0];swgt=solar[inband,2];fdense=np.array([np.interp(sw,w,row) for row in f]);full=np.trapezoid(solar[:,2],solar[:,0]);band=np.trapezoid(swgt,sw);frac=band/full;lo=np.trapezoid(fdense*swgt[None,:],sw,axis=1)/full;bandmean=lo/frac
with (root/'renderer/local-data/isfh-am15g.csv').open(encoding='utf8',newline='') as file:others=[r for r in csv.DictReader(file) if r['material_name']=='render_light_blue']
key=('theta_in','phi_in','theta_out','phi_out');assert len(rows)==len(others)==1258 and all(tuple(x[k] for k in key)==tuple(y[k] for k in key) for x,y in zip(rows,others));obs=np.array([float(r['brdf']) for r in others]);outside=(obs-lo)/(1-frac);violations=outside<0;i=int(np.argmin(outside));print(f'rows={len(rows)} full_band_fraction={frac:.9f} violations={violations.sum()} outside_min={outside.min():.9f} worst_minimum={lo[i]:.9f} official={obs[i]:.9f} gap={lo[i]-obs[i]:.9f}');print('worst_angles',tuple(rows[i][k] for k in key));print(f'w550_w1030_correlation={np.corrcoef(f[:,30],f[:,-1])[0,1]:.9f}')
ti0=np.array([float(r['theta_in']) for r in rows]);to0=np.array([float(r['theta_out']) for r in rows]);isogroup=(np.abs(ti0)<.1)&(np.abs(to0-45)<.1)
for label,values in [('spectral550',f[isogroup,30]),('broadband',obs[isogroup])]:
 print(f'normal_incidence_45_{label} n={len(values)} min={values.min():.9f} max={values.max():.9f} mean={values.mean():.9f} sample_sd={values.std(ddof=1):.9f} cv_percent={100*values.std(ddof=1)/values.mean():.9f}')

below=obs<f.min(axis=1);above=obs>f.max(axis=1);j=next(j for j,r in enumerate(rows) if tuple(r[k] for k in key)==('27.0','180.0','60.0','112.5'))
print(f'within_band_convex_violations={int((below|above).sum())} below={below.sum()} above={above.sum()} example_min={f[j].min():.9f} example_max={f[j].max():.9f} example_official={obs[j]:.9f}')

weights=np.interp(w,solar[:,0],solar[:,2]);spectral=np.trapezoid(f*weights[None,:],w,axis=1)/np.trapezoid(weights,w)
ti=np.array([float(r['theta_in']) for r in rows]);to=np.array([float(r['theta_out']) for r in rows]);pi=np.array([float(r['phi_in']) for r in rows]);po=np.array([float(r['phi_out']) for r in rows]);phi=np.abs((po-pi+180)%360-180);ang=np.sin(np.radians(np.minimum(ti,to)))
d=(ti[:,None]-ti[None,:])**2+(to[:,None]-to[None,:])**2+(ang[:,None]*(phi[:,None]-phi[None,:]))**2;d[d<1]=np.inf
nearest=np.argmin(d,axis=1);rng=np.random.default_rng(678);random=rng.integers(len(rows),size=len(rows));spec550=f[:,30]
print(f'near_random_550={np.mean(np.abs(spec550-spec550[nearest])):.9f}/{np.mean(np.abs(spec550-spec550[random])):.9f} near_random_broad={np.mean(np.abs(obs-obs[nearest])):.9f}/{np.mean(np.abs(obs-obs[random])):.9f}')
for k in (1,12,32,128):
 ii=np.argpartition(d,k-1,axis=1)[:,:k];x=spectral[ii].mean(axis=1);y=obs[ii].mean(axis=1);print(f'angular_neighbor_k={k} smoothed_correlation={np.corrcoef(x,y)[0,1]:.9f}')
sc=spectral-spectral.mean();oc=obs-obs.mean();lags=np.array([np.dot(np.roll(sc,k),oc)/(np.linalg.norm(sc)*np.linalg.norm(oc)) for k in range(len(sc))]);print(f'zero_shift_correlation={lags[0]:.9f} best_fixed_shift_correlation={lags.max():.9f} shift={np.argmax(lags)}');assert violations.sum()==75 and np.isfinite(lags).all();print('assert: passed')
