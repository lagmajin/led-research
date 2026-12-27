"""Plot 2×2 facet/tilt experiment and measured photometry."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

p=Path('renderer/output117-compare')
names=['round_straight','facet_straight','round_tilt','facet_tilt']
data={name:np.genfromtxt(p/f'{name}.csv',delimiter=',',names=True) for name in names}
im=Image.new('RGB',(1500,850),'white');d=ImageDraw.Draw(im)
small=ImageFont.truetype('arial.ttf',19);title=ImageFont.truetype('arial.ttf',30);font=ImageFont.truetype('arial.ttf',24)
l,r,t,b=125,1440,105,735;ymax=550
def xy(x,y):return (l+(r-l)*x/90,b-(b-t)*y/ymax)
for v in range(0,551,100):
 y=xy(0,v)[1];d.line([(l,y),(r,y)],fill='#ddd');d.text((45,y-12),str(v),font=small,fill='black')
for v in range(0,91,15):
 x=xy(v,0)[0];d.line([(x,t),(x,b)],fill='#eee');d.text((x-10,b+10),str(v),font=small,fill='black')
d.rectangle((l,t,r,b),outline='black',width=2)
lines=[('Measured azimuth average',data['round_straight'],'measured_cd','#1364ad'),('512 facets, 0 deg tilt',data['round_straight'],'model_cd','#d6502a'),('24 facets, 0 deg tilt',data['facet_straight'],'model_cd','#258348'),('512 facets, 5 deg tilt',data['round_tilt'],'model_cd','#9a59b1'),('24 facets, 5 deg tilt',data['facet_tilt'],'model_cd','#b98c00')]
for label,arr,col,color in lines:d.line([xy(x,y) for x,y in zip(arr['theta_deg'],arr[col])],fill=color,width=4)
d.text((l,28),'Facets and filament tilt: flux-matched comparison',font=title,fill='black')
d.text((l,790),'Angle from optical axis (degrees)  /  Luminous intensity (cd)',font=font,fill='black')
for i,(label,_,__,color) in enumerate(lines):
 yy=t+12+i*29;d.line((l+18,yy+12,l+63,yy+12),fill=color,width=4);d.text((l+76,yy),label,font=small,fill='black')
im.save(p/'angular.png')
