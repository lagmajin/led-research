"""Plot measured angular bins and independently sampled candidate models."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

root=Path('renderer/output116-fit')
old=np.genfromtxt(root/'previous.csv',delimiter=',',names=True)
new=np.genfromtxt(root/'selected.csv',delimiter=',',names=True)
im=Image.new('RGB',(1500,850),'white');d=ImageDraw.Draw(im)
font=ImageFont.truetype('arial.ttf',24);small=ImageFont.truetype('arial.ttf',19);title=ImageFont.truetype('arial.ttf',30)
l,r,t,b=125,1440,105,735; ymax=550
def xy(x,y):return (l+(r-l)*x/90,b-(b-t)*y/ymax)
for v in range(0,551,100):
 y=xy(0,v)[1];d.line([(l,y),(r,y)],fill='#ddd');d.text((45,y-12),str(v),font=small,fill='black')
for v in range(0,91,15):
 x=xy(v,0)[0];d.line([(x,t),(x,b)],fill='#eee');d.text((x-10,b+10),str(v),font=small,fill='black')
d.rectangle((l,t,r,b),outline='black',width=2)
for data,name,color in [(old,'measured_cd','#1364ad'),(old,'model_cd','#db502d'),(new,'model_cd','#318447')]:
 d.line([xy(x,y) for x,y in zip(data['theta_deg'],data[name])],fill=color,width=4)
d.text((l,28),'Halogen spot: measured profile and physical models',font=title,fill='black')
d.text((l,790),'Angle from optical axis (degrees)  /  Luminous intensity (cd)',font=font,fill='black')
for i,(label,color) in enumerate([('Measured (azimuth average)','#1364ad'),('Previous cone / perfect mirror','#db502d'),('Fitted cone / NIST Al sample','#318447')]):
 yy=t+12+i*29;d.line((l+18,yy+12,l+63,yy+12),fill=color,width=4);d.text((l+76,yy),label,font=small,fill='black')
im.save(root/'angular.png')
