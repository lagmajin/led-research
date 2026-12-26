from pathlib import Path
import csv,numpy as np
root=Path(__file__).resolve().parent.parent;d=root/'renderer/local-data'
with (d/'isfh-spectral-full.csv').open(encoding='utf8',newline='') as f:r=csv.DictReader(f);cols=r.fieldnames;rs=list(r)
with (d/'isfh-am15g.csv').open(encoding='utf8',newline='') as f:bs=list(csv.DictReader(f))
key=('material_name','theta_in','phi_in','theta_out','phi_out');assert len(rs)==len(bs) and all(tuple(x[k] for k in key)==tuple(y[k] for k in key) for x,y in zip(rs,bs))
w=np.array([float(c[1:]) for c in cols[5:]]);sun=np.loadtxt(d/'astmg173.csv',delimiter=',',skiprows=2);sw=np.interp(w,sun[:,0],sun[:,2]);groups=sorted(set(x['material_name'] for x in rs));print('matched_rows',len(rs),'material_count',len(groups))
for name in groups:
 ids=[i for i,x in enumerate(rs) if x['material_name']==name];spec=np.array([[float(rs[i][c]) for c in cols[5:]] for i in ids]);avg=np.trapezoid(spec*sw[None,:],w,axis=1)/np.trapezoid(sw,w);b=np.array([float(bs[i]['brdf']) for i in ids]);cor=np.corrcoef(avg,b)[0,1];err=np.sqrt(np.mean((avg-b)**2));print(f'material={name} n={len(ids)} correlation={cor:.9f} rmse={err:.9f}')
assert len(groups)==10;print('assert: passed')
