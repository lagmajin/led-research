"""Render an idealized paper patch and compare 34 measured illuminances to HDR.

Source: Hanus et al., Buildings 15(12):2131 (2025), DOI 10.3390/buildings15122131.
Original workbook is downloaded from OSF locally; no raw workbook redistribution.
The illumination is measured input, not a reconstruction of the real room.
"""
from pathlib import Path
import sys,tempfile,json,zipfile,xml.etree.ElementTree as ET,hashlib,urllib.request
sys.path.insert(0,tempfile.gettempdir()+'/mitsuba-rgltest')
import numpy as np,mitsuba as mi
root=Path(__file__).resolve().parent;file=root/'local-data/classroom84/Classroom Measurements.xlsx';url='https://osf.io/download/6829f84466dd5140decacd7e/';expected='31a4e3b2293449c93eaf56d7292ac2d7914b4bb1c1d00d87aba0c8c0ce5f0904'
file.parent.mkdir(parents=True,exist_ok=True)
if not file.exists():file.write_bytes(urllib.request.urlopen(url,timeout=60).read())
assert hashlib.sha256(file.read_bytes()).hexdigest()==expected
n={'x':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
with zipfile.ZipFile(file) as z:
 strings=[''.join(t.text or '' for t in si.findall('.//x:t',n)) for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('x:si',n)]
 tree=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
rows={}
for row in tree.findall('.//x:sheetData/x:row',n):
 i=int(row.get('r'))
 if i not in range(5,39):continue
 d={}
 for c in row.findall('x:c',n):
  col=''.join(ch for ch in c.get('r') if ch.isalpha());v=c.find('x:v',n)
  if v is None:continue
  d[col]=strings[int(v.text)] if c.get('t')=='s' else float(v.text)
 rows[i]=d
assert len(rows)==34 and all(r.get('D')=='Y' for r in rows.values())
mi.set_variant('cuda_ad_mono');T=mi.ScalarTransform4f;rho=.76
scene=mi.load_dict({'type':'scene','integrator':{'type':'path','max_depth':4},'sensor':{'type':'perspective','to_world':T.look_at(origin=[0,0,2],target=[0,0,0],up=[0,1,0]),'fov':30,'film':{'type':'hdrfilm','width':32,'height':32,'pixel_format':'luminance'},'sampler':{'type':'independent','sample_count':4096}},'patch':{'type':'rectangle','to_world':T.scale([2,2,1]),'bsdf':{'type':'diffuse','reflectance':rho}},'env':{'type':'constant','radiance':1/np.pi}})
image=np.asarray(mi.render(scene,seed=8609,spp=4096));response=float(image[10:22,10:22].mean());analytic=rho/np.pi;print('rendered_response_cd_m2_per_lx',response,'analytic',analytic,'relative_error',response/analytic-1);assert abs(response/analytic-1)<.01
results={}
for kind,rr in [('desks',range(5,29)),('whiteboard',range(29,39)),('all_paper',range(5,39))]:
 results[kind]={}
 for col,label in [('G','southeast'),('H','south'),('I','southwest')]:
  pairs=np.array([(rows[i]['E'],rows[i][col]) for i in rr if isinstance(rows[i].get('E'),(float,int)) and isinstance(rows[i].get(col),(float,int))]);pred=pairs[:,0]*response;meas=pairs[:,1];diff=pred-meas
  value={'n':len(diff),'rmse_cd_m2':float(np.sqrt(np.mean(diff**2))),'mae_cd_m2':float(np.mean(abs(diff))),'bias_cd_m2':float(diff.mean()),'mape_percent':float(100*np.mean(abs(diff)/meas))};results[kind][label]=value;print(kind,label,value)
out=root/'output-classroom86';out.mkdir(exist_ok=True);(out/'summary.json').write_text(json.dumps({'source':'https://doi.org/10.3390/buildings15122131','workbook_sha256':expected,'model':'ideal Lambert paper; measured illuminance as input, not full room','reflectance':rho,'rendered_response_cd_m2_per_lx':response,'render_spp':4096,'seed':8609,'results':results},indent=2),encoding='utf8')
