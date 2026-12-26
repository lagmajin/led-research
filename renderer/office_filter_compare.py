"""Side-by-side crops of identical scene/seeds with box and Gaussian filters."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from tube_hdr import pixels
root=Path(__file__).resolve().parent; box=np.mean([np.load(root/f'output-quality-box-seed{i}/room_linear.npy') for i in (810,811)],axis=0,dtype=np.float64);gauss=np.mean([np.load(root/f'output-quality-fluorescent-seed{i}/room_linear.npy') for i in (810,811)],axis=0,dtype=np.float64)
# high-contrast portion around the same lamp, crop in the output pixel grid
x0,x1,y0,y1=540,1010,230,365;ycoef=np.array([.2126729,.7151522,.0721750]); results=[]
for name,image in (('box',box),('gaussian',gauss)):
 crop=image[y0:y1,x0:x1];y=crop@ycoef;vertical=np.abs(np.diff(y,axis=0));print(name,'crop_y_mean',f'{y.mean():.12f}','mean_abs_vertical_difference',f'{vertical.mean():.12f}','max_vertical_difference',f'{vertical.max():.12f}')
 results.append(Image.fromarray(pixels(crop,20)).resize(((x1-x0)*2,(y1-y0)*2),Image.Resampling.NEAREST))
out=Image.new('RGB',(results[0].width,results[0].height*2+56),(24,24,24));draw=ImageDraw.Draw(out)
for i,label in enumerate(('BOX (2048 spp)','GAUSSIAN sigma=0.6 (2048 spp)')):
 y=i*(results[0].height+28);draw.text((8,y+6),label,fill='white');out.paste(results[i],(0,y+28))
dest=root/'output-quality-filter-compare';dest.mkdir(exist_ok=True);out.save(dest/'crop.png');print('crop',dest/'crop.png')
