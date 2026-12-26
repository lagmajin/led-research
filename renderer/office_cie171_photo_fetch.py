"""Fetch Belgian EPBD's CIE171 4.1 CFL EULUMDAT archives safely.

The source publishes the files as digital transcriptions of CIE 171:2006:
https://epbd.be/nl/verlichting-erkenningsprocedure/
Public download does not itself establish a redistribution licence; keep files
in local-data. Zip and extracted-byte SHA-256 are pinned. Existing differing
files are never overwritten. Extraction uses an allowlisted archive member and
does not use ZipFile.extract().
"""
from pathlib import Path
import argparse,hashlib,io,urllib.request,zipfile
BASE='https://epbd.be/wp-content/uploads/2020/11/'
ARCHIVE_SHA=(
 '05df8177822aa257a20c834c7cf3f870d07dfb090a1b6c4ea225b6e6c9dfb6f8',
 '90a290b05ab009c45f6d17714003dc21356a0f6a36f395e069aaed53e9131f46',
 '0a7c80e7efef1b8134a8379a5077db6694d844aa7ac02ddd9738300789665229',
 '9a23670dba59f00bf846939e68b297e9645ab49e3c0827aa7bf9df44e6d5973a')
DATA_SHA=(
 '0cc3285ebe9c6313bbb85a183fef8f2f6efaa1398284bee0d742baff6ed7b167',
 '1c7523043bb7cc67baf342fb3cdf369404af88ae960651b0491a71ba3a6c9d62',
 '881f4b8f4cd238d960fff5e400de1ca976cb4373fc6a726e1b0fbb44c0e0e9ea',
 '93cf893d216d4bc6e96f71eabe335beea3346d3ec04926221746dbfcaceb9be4')
def sha(data):return hashlib.sha256(data).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'local-data/cie171');p.add_argument('--timeout',type=float,default=30);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 for i in range(1,5):
  stem=f'CIE_171_test_cases_CFL_Lum{i}';target=a.output/(stem+'.ldt')
  if target.exists():
   actual=sha(target.read_bytes())
   if actual!=DATA_SHA[i-1]:raise RuntimeError(f'existing file differs; refusing overwrite: {target}')
   print(f'cached {target} SHA256 {actual}');continue
  url=BASE+stem+'.zip'
  with urllib.request.urlopen(url,timeout=a.timeout) as response:raw=response.read()
  actual=sha(raw)
  if actual!=ARCHIVE_SHA[i-1]:raise RuntimeError(f'archive hash mismatch {url}: {actual}')
  with zipfile.ZipFile(io.BytesIO(raw)) as archive:
   if archive.namelist()!=[stem+'.ldt']:raise RuntimeError('unexpected archive members')
   data=archive.read(stem+'.ldt')
  if sha(data)!=DATA_SHA[i-1]:raise RuntimeError('data hash mismatch')
  # Exclusive creation protects a concurrently created file.
  with target.open('xb') as f:f.write(data)
  print(f'downloaded {target} SHA256 {DATA_SHA[i-1]}')
if __name__=='__main__':main()
