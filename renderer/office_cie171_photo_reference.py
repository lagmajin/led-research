"""Safely compare case 4.1 measurement bands to EPBD's official workbook.

Download the public XLSM-in-ZIP only from its stated source and verify a pinned
archive hash. Read inert XML with the standard library; never execute macros.
The published workbook is used from local-data and is not redistributed.
"""
from pathlib import Path
import argparse,csv,hashlib,io,urllib.request,zipfile,xml.etree.ElementTree as ET
URL='https://epbd.be/wp-content/uploads/2020/12/doc_1_3_P_EN_Lighting_software_Recognition_EPB_20110610.zip'
SHA='ea8b8df1df885464f663e25c08e7c14f291b2177b7016688feb4081ac6818a44'
MEMBER='doc_1_3_P_EN_Lighting_software_Recognition_EPB_20110610.xlsm'
NS={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
HERE=Path(__file__).resolve().parent

def get_archive(target,timeout=30):
 target=Path(target)
 if target.exists():
  data=target.read_bytes()
  if hashlib.sha256(data).hexdigest()!=SHA:raise RuntimeError(f'existing archive differs; refusing overwrite: {target}')
  return data
 with urllib.request.urlopen(URL,timeout=timeout) as response:data=response.read()
 if hashlib.sha256(data).hexdigest()!=SHA:raise RuntimeError('downloaded archive hash mismatch')
 target.parent.mkdir(parents=True,exist_ok=True)
 with target.open('xb') as f:f.write(data)
 return data

def read_bands(data):
 if hashlib.sha256(data).hexdigest()!=SHA:raise ValueError('archive hash mismatch')
 with zipfile.ZipFile(io.BytesIO(data)) as outer:
  if outer.namelist()!=[MEMBER]:raise ValueError('unexpected archive members')
  book=outer.read(MEMBER)
 with zipfile.ZipFile(io.BytesIO(book)) as workbook:
  # Fixed paths are verified via version/hash and contain no executed code.
  shared=ET.fromstring(workbook.read('xl/sharedStrings.xml'))
  strings=[''.join(item.itertext()) for item in shared]
  root=ET.fromstring(workbook.read('xl/worksheets/sheet7.xml'))
 values={}
 for cell in root.findall('.//m:sheetData/m:row/m:c',NS):
  v=cell.find('m:v',NS)
  if v is None or v.text is None:continue
  values[cell.attrib['r']]=strings[int(v.text)] if cell.get('t')=='s' else v.text
 assert 'Configuration 1' in values['B2']
 bands=[]
 for pos in range(1,8):
  highrow=7+7*(pos-1);lowrow=9+7*(pos-1)
  assert values[f'B{highrow}']=='MB UL' and values[f'B{lowrow}']=='MB LL'
  for sensor,col in enumerate('CDEFGHI',1):
   lo=int(float(values[f'{col}{lowrow}']));hi=int(float(values[f'{col}{highrow}']))
   assert 0<=lo<=hi;bands.append((pos,sensor,lo,hi))
 assert len(bands)==49
 return bands

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,default=HERE/'local-data/cie171/EPBD_CIE171_reference.zip');p.add_argument('--csv',type=Path,default=HERE.parent/'experiments/simulation/73-cie171-49/measurement_bands.csv');a=p.parse_args()
 data=get_archive(a.archive);bands=read_bands(data)
 with a.csv.open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
 assert len(rows)==49
 for row,actual in zip(rows,bands):
  expected=tuple(int(row[k]) for k in ('position','sensor','lower_lx','upper_lx'))
  assert expected==actual, f'mismatch: CSV {expected}, workbook {actual}'
 print('archive',a.archive,'sha256',SHA)
 print('EPBD workbook case 4.1: 49 measured-band lower/upper rows equal CSV; macro not executed')
 print('published_radiance_lx column not checked: it is other-software output, not measurement')
if __name__=='__main__':main()
