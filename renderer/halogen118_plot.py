"""Draw facet-count and filament-tilt sensitivity from traced angular bins."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

root=Path('renderer/output118-sensitivity')
small=ImageFont.truetype('arial.ttf',19);title=ImageFont.truetype('arial.ttf',30);font=ImageFont.truetype('arial.ttf',24)
def plot(filename,label,cases):
 im=Image.new('RGB',(1500,850),'white');d=ImageDraw.Draw(im);l,r,t,b=125,1440,105,735;ymax=550
 def xy(x,y):return (l+(r-l)*x/90,b-(b-t)*y/ymax)
 for v in range(0,551,100):
  yy=xy(0,v)[1];d.line([(l,yy),(r,yy)],fill='#ddd');d.text((45,yy-12),str(v),font=small,fill='black')
 for v in range(0,91,15):
  xx=xy(v,0)[0];d.line([(xx,t),(xx,b)],fill='#eee');d.text((xx-10,b+10),str(v),font=small,fill='black')
 d.rectangle((l,t,r,b),outline='black',width=2)
 first=np.genfromtxt(root/f'profile-{cases[0][0]}-{cases[0][1]:g}.csv',delimiter=',',names=True)
 lines=[('Measured (azimuth average)',first,'measured_cd','#1364ad')]
 colors=['#d6502a','#258348','#9a59b1','#b98c00','#a43b71']
 for (n,a),color in zip(cases,colors):lines.append((f'{n} facets, tilt {a:g} deg',np.genfromtxt(root/f'profile-{n}-{a:g}.csv',delimiter=',',names=True),'model_cd',color))
 for _,arr,col,color in lines:d.line([xy(x,y) for x,y in zip(arr['theta_deg'],arr[col])],fill=color,width=4)
 d.text((l,28),label,font=title,fill='black');d.text((l,790),'Angle from optical axis (degrees)  /  Luminous intensity (cd)',font=font,fill='black')
 for i,(text,_,__,color) in enumerate(lines):
  y=t+12+i*29;d.line((l+18,y+12,l+63,y+12),fill=color,width=4);d.text((l+76,y),text,font=small,fill='black')
 im.save(root/filename)
plot('tilt.png','Assumed filament tilt: same 24-facet reflector',[(24,0),(24,2.5),(24,5),(24,10),(24,15)])
plot('facets.png','Assumed facet count: same 5-degree filament tilt',[(12,5),(24,5),(48,5),(512,5)])
