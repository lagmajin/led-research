from pathlib import Path
import urllib.request,urllib.parse,json
root=Path(__file__).resolve().parent;url='https://data.uni-hannover.de/api/3/action/package_activity_list?'+urllib.parse.urlencode({'id':'aa433cef-c6e3-470a-9e28-a7181fd94f42','limit':100,'include_data':'true'})
j=json.load(urllib.request.urlopen(url,timeout=30));assert j['success'];out=[]
for x in j['result']:
 p=x.get('data',{}).get('package',{});items=[{'name':r.get('name'),'size':r.get('size'),'last_modified':r.get('last_modified'),'id':r.get('id')} for r in p.get('resources',[]) if r.get('name') in ('brdf_data_spectral.csv','brdf_data_am15g.csv')];out.append({'timestamp':x.get('timestamp'),'version':p.get('version'),'resources':items})
target=root/'local-data/isfh-history-sanitized.json';target.parent.mkdir(exist_ok=True);target.write_text(json.dumps(out,indent=2),encoding='utf8');print('saved sanitized public metadata',target,'snapshots',len(out))
