"""Fetch pinned source archives and extract relative lamp spectra; no original data redistributed."""
from pathlib import Path
import urllib.request, hashlib, zipfile, csv, io, xml.etree.ElementTree as ET
import numpy as np
root=Path(__file__).resolve().parent/'local-data'
root.mkdir(parents=True,exist_ok=True)
items=[('getty-neon.xlsx','https://www.getty.edu/publications/neon/_assets/downloads/neon-appendix-4-gas-identification.xlsx','d55448dfb61b67a42b85d9718f3da8afb62d8b6f4315dfa8368e9a256f508da6'),('hdm-lamps.zip','https://www.hdm-stuttgart.de/open-film-tools/english/cinelight_spectra/OFTP_full-sample-package_v2.zip','0e47c994eca27e32217ba81705efd057b25ff9bf835bdd252540394d9fa30934')]
for name,url,sha in items:
 p=root/name
 if not p.exists(): p.write_bytes(urllib.request.urlopen(url,timeout=90).read())
 if hashlib.sha256(p.read_bytes()).hexdigest()!=sha: raise ValueError('source hash mismatch: '+str(p))
 print(name,sha)
z=zipfile.ZipFile(root/'hdm-lamps.zip'); rows=list(csv.reader(io.StringIO(z.read('CMT_Kinoflo_FL_normalized_v2.csv').decode('utf-8-sig')),delimiter=';'))
w=np.array(rows[0][1:],float); row=next(r for r in rows if r and r[0]=='CMT_Kinoflo_4feet4bank_L1_KF55_FL_EVG-4feet_no_Eggcrate'); v=np.array(row[1:],float)
np.savetxt(root/'hdm-kf55.csv',np.c_[w,v],delimiter=',');print('HdM',len(w),w[0],w[-1])
z=zipfile.ZipFile(root/'getty-neon.xlsx'); tree=ET.fromstring(z.read('xl/worksheets/sheet2.xml')); n={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}; points=[]
for row in tree.findall('.//m:row',n):
 c={x.get('r'):x.findtext('m:v',namespaces=n) for x in row.findall('m:c',n)};i=row.get('r');a=c.get('A'+i);d=c.get('D'+i)
 try: x,y=float(a),float(d)
 except (TypeError,ValueError): continue
 if 360<=x<=830: points.append((x,y))
a=np.array(points);assert a.shape==(471,2) and np.all(np.diff(a[:,0])==1) and np.all(a[:,1]>=0)
np.savetxt(root/'getty-neon-reference.csv',a,delimiter=',');print('Getty',len(a),a[0,0],a[-1,0])
