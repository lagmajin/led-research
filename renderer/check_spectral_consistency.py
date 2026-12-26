from pathlib import Path
import csv,numpy as np
root=Path(__file__).resolve().parent.parent
p=root/'experiments/simulation/64-measured-spectral-brdf/render_light_blue.csv'
with p.open(encoding='utf8',newline='') as f:r=csv.DictReader(f);cols=r.fieldnames;rows=list(r)
with (root/'renderer/local-data/isfh-spectral-full.csv').open(encoding='utf8',newline='') as f:
 full_reader=csv.DictReader(f);original=[row for row in full_reader if row['material_name']=='render_light_blue'];assert full_reader.fieldnames==cols and original==rows
print('official_spectral_rows_identical',len(original))
w=np.array([float(c[1:]) for c in cols[5:]]);vals=np.array([[float(x[c]) for c in cols[5:]] for x in rows]);solar=np.loadtxt(root/'renderer/local-data/astmg173.csv',delimiter=',',skiprows=2);weight=np.interp(w,solar[:,0],solar[:,2]);pred=np.trapezoid(vals*weight,w,axis=1)/np.trapezoid(weight,w)
with (root/'renderer/local-data/isfh-am15g.csv').open(encoding='utf8',newline='') as f:other=[x for x in csv.DictReader(f) if x['material_name']=='render_light_blue']
keys=('theta_in','phi_in','theta_out','phi_out');mapping={tuple(float(x[k]) for k in keys):float(x['brdf']) for x in other};a=np.array([mapping[tuple(float(x[k]) for k in keys)] for x in rows]);assert len(rows)==len(other)==len(mapping)==1258
err=np.abs(pred-a);print(f'rows={len(rows)} correlation={np.corrcoef(pred,a)[0,1]:.9f} rmse={np.sqrt(np.mean(err**2)):.9f} mean_abs={err.mean():.9f} median_abs={np.median(err):.9f} max_abs={err.max():.9f} spectral_mean={pred.mean():.9f} broadband_mean={a.mean():.9f}')
full=np.trapezoid(solar[:,2],solar[:,0]);interval=(solar[:,0]>=400)&(solar[:,0]<=1030);band=np.trapezoid(solar[interval,2],solar[interval,0]);print(f'astm_full={full:.9f} band_400_1030={band:.9f} fraction={band/full:.9f}');assert np.isfinite(err).all();print('assert: passed')
