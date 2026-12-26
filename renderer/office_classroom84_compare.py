"""Compare published HDR luminance and lux-meter values at classroom desk points.

XLSX retrieved from OSF, remains local: the project licence is not specified.
"""
from pathlib import Path
import hashlib,urllib.request,zipfile,xml.etree.ElementTree as ET,json
import numpy as np
url='https://osf.io/download/6829f84466dd5140decacd7e/'
sha='31a4e3b2293449c93eaf56d7292ac2d7914b4bb1c1d00d87aba0c8c0ce5f0904'
p=Path(__file__).parent/'local-data/classroom84/Classroom Measurements.xlsx';p.parent.mkdir(parents=True,exist_ok=True)
if not p.exists():p.write_bytes(urllib.request.urlopen(url,timeout=60).read())
assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
ns={'x':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
with zipfile.ZipFile(p) as z:
 strings=[''.join(t.text or '' for t in si.findall('.//x:t',ns)) for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('x:si',ns)]
 tree=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
rows={}
for row in tree.findall('.//x:sheetData/x:row',ns):
 i=int(row.get('r'))
 if i not in range(5,29):continue
 vals={}
 for c in row.findall('x:c',ns):
  col=''.join(ch for ch in c.get('r') if ch.isalpha());v=c.find('x:v',ns)
  if v is None:continue
  vals[col]=strings[int(v.text)] if c.get('t')=='s' else float(v.text)
 rows[i]=vals
assert len(rows)==24 and all(r.get('D')=='Y' for r in rows.values())
summary={}
for col,label in [('G','southeast'),('H','south'),('I','southwest')]:
 pairs=np.array([(r['E'],r[col]) for r in rows.values() if isinstance(r.get('E'),(float,int)) and isinstance(r.get(col),(float,int))]);delta=np.pi*pairs[:,1]/.76-pairs[:,0]
 res={'n':len(pairs),'mae_lx':float(np.mean(abs(delta))),'rmse_lx':float(np.sqrt(np.mean(delta**2))),'bias_lx':float(delta.mean()),'mape_percent':float(np.mean(abs(delta)/pairs[:,0])*100)};summary[label]=res;print(label,res)
assert [summary[n]['n'] for n in ('southeast','south','southwest')]==[21,24,23]
out=Path(__file__).parent/'output-mixed84-viewer';out.mkdir(exist_ok=True);(out/'classroom_hdr_meter_comparison.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
