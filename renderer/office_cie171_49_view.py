"""Make a labelled 49-point comparison image; requires Pillow and NumPy."""
from pathlib import Path
import csv
import numpy as np
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parent.parent;path=root/'experiments/simulation/73-cie171-49/results.csv'
with path.open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
assert len(rows)==49
low=np.array([float(x['measured_band_low_lx']) for x in rows]);high=np.array([float(x['measured_band_high_lx']) for x in rows]);model=np.array([float(x['measured_profile_lx']) for x in rows]);mid=(low+high)/2;diff=model-mid
im=Image.new('RGB',(1536,670),'#f8f8f6');d=ImageDraw.Draw(im)
fontpath=Path('C:/Windows/Fonts/segoeui.ttf');fb=Path('C:/Windows/Fonts/segoeuib.ttf');font=ImageFont.truetype(str(fontpath),18) if fontpath.exists() else ImageFont.load_default();small=ImageFont.truetype(str(fontpath),14) if fontpath.exists() else ImageFont.load_default();large=ImageFont.truetype(str(fb),26) if fb.exists() else ImageFont.load_default();head=ImageFont.truetype(str(fb),18) if fb.exists() else ImageFont.load_default()
def rgb_mix(a,b,t):return tuple(int(round(x*(1-t)+y*t)) for x,y in zip(a,b))
def color(v,delta):
 if delta:
  t=np.clip((v+20)/40,0,1)
  return rgb_mix((39,93,148),(242,242,235),t*2) if t<=.5 else rgb_mix((242,242,235),(194,78,56),(t-.5)*2)
 t=np.clip((v-65)/65,0,1);return rgb_mix((38,79,114),(250,219,145),t)
d.text((42,18),'CIE 171: 49 workplane points',font=large,fill='#20242a');d.text((42,56),'Measured-band midpoints vs. measured-photometry render  |  four independent seeds',font=font,fill='#454c54')
labels=['Published-band midpoint (lx)','Measured-profile model (lx)','Model minus midpoint (lx)'];series=[mid,model,diff]
for pane,(title,v) in enumerate(zip(labels,series)):
 x0=42+pane*504;y0=134;d.text((x0,96),title,font=head,fill='#20242a')
 for i in range(7):
  for j in range(7):
   k=7*i+j;x=x0+58*j;y=y0+58*i;d.rectangle((x,y,x+55,y+55),fill=color(v[k],pane==2),outline='#fff',width=1);label=f'{v[k]:.0f}' if pane<2 else f'{v[k]:+.1f}';bbox=d.textbbox((0,0),label,font=small);tw=bbox[2]-bbox[0];d.text((x+28-tw/2,y+17),label,font=small,fill='#17202a')
 d.text((x0,y0+416),'rows: position 1–7  |  columns: sensor 1–7',font=small,fill='#565d64')
d.text((42,602),'Reference: midpoint of rounded measurement-band bounds, not the raw measurement.',font=font,fill='#343b42');d.text((42,629),'Model: measured lamp distributions; point-source and diffuse-room assumptions. Not CIE conformance.',font=small,fill='#565d64')
out=root/'renderer/output-cie171-49-summary/49point.png';out.parent.mkdir(parents=True,exist_ok=True);im.save(out);print(out)
