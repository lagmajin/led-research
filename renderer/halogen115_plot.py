"""Plot solid-angle-bin comparison without resampling raw Monte Carlo data."""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont

p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('renderer/output115-trace-final/angular.csv'));p.add_argument('--output',type=Path,default=Path('renderer/output115-trace-final/angular.png'));a=p.parse_args()
d=np.genfromtxt(a.input,delimiter=',',names=True)
im=Image.new('RGB',(1500,850),'white'); draw=ImageDraw.Draw(im)
font=ImageFont.truetype('arial.ttf',24);small=ImageFont.truetype('arial.ttf',19);title=ImageFont.truetype('arial.ttf',30)
left,right,top,bottom=125,1440,105,735; ymax=550
def xy(x,y): return (left+(right-left)*x/90, bottom-(bottom-top)*y/ymax)
for v in range(0,551,100):
    y=xy(0,v)[1];draw.line([(left,y),(right,y)],fill='#dddddd');draw.text((45,y-12),str(v),font=small,fill='black')
for v in range(0,91,15):
    x=xy(v,0)[0];draw.line([(x,top),(x,bottom)],fill='#eeeeee');draw.text((x-10,bottom+10),str(v),font=small,fill='black')
draw.rectangle((left,top,right,bottom),outline='black',width=2)
for name,color in [('measured_cd','#1364ad'),('model_cd','#db502d'),('direct_cd','#318447')]:
    draw.line([xy(x,y) for x,y in zip(d['theta_deg'],d[name])],fill=color,width=4)
draw.text((left,28),'Halogen spot: forward-traced geometry vs measured profile',font=title,fill='black')
draw.text((left,790),'Angle from optical axis (degrees)  /  Luminous intensity (cd)',font=font,fill='black')
for i,(text,color) in enumerate([('Measured GU10 (azimuth average)','#1364ad'),('Assumed geometry, flux matched','#db502d'),('Direct filament only','#318447')]):
    xx=left+18;yy=top+12+i*29;draw.line((xx,yy+12,xx+45,yy+12),fill=color,width=4);draw.text((xx+58,yy),text,font=small,fill='black')
im.save(a.output)
