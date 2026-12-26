from pathlib import Path
import hashlib,urllib.request
items=[('isfh-spectral-full.csv','https://data.uni-hannover.de/dataset/aa433cef-c6e3-470a-9e28-a7181fd94f42/resource/85b65c49-67de-41d1-8d1b-6647de388c2b/download/brdf_data_spectral.csv','7f5783b047fbff5d7b8bb771058faedc024d5e6971f2fb6558b51fde496525fc'),('isfh-am15g.csv','https://data.uni-hannover.de/dataset/aa433cef-c6e3-470a-9e28-a7181fd94f42/resource/7d811a0d-54e0-4436-afb4-cc41e47fd5b1/download/brdf_data_am15g.csv','c747bfeb76be9838cc863150b59633e2363861fe2162b08ed3a1f30c470dde29'),('astmg173.csv','https://raw.githubusercontent.com/pvlib/pvlib-python/main/pvlib/data/ASTMG173.csv','91964ac23c0ec82dbbda4a7f160a5f5faf551dfe18ffae7e2446d74b57ee7859')]
p=Path(__file__).resolve().parent/'local-data';p.mkdir(exist_ok=True)
for name,url,expected in items:
 data=urllib.request.urlopen(url,timeout=40).read();digest=hashlib.sha256(data).hexdigest()
 if digest!=expected:raise ValueError(name+' changed; check data version: '+digest)
 (p/name).write_bytes(data);print('saved',p/name,digest)
