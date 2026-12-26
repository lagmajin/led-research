from pathlib import Path
import argparse
import numpy as np
from eye import apply_glare, encode, write_png, write_viewer

parser=argparse.ArgumentParser(description='保存した線形画像の眼内散乱表示を切り替える')
parser.add_argument('--input',type=Path,default=Path(__file__).resolve().parent/'output'/'room_linear.npy')
parser.add_argument('--output',type=Path,default=None)
parser.add_argument('--glare',choices=['on','off','both'],default='both')
parser.add_argument('--amount',type=float,default=.18)
parser.add_argument('--exposure',type=float,default=8.)
args=parser.parse_args()
if not 0<=args.amount<=1 or not np.isfinite(args.exposure) or args.exposure<=0:parser.error('散乱率は 0–1、露出は正にしてください')
try: img=np.load(args.input,allow_pickle=False)
except (ValueError,OSError) as exc:parser.error('線形画像を読み込めません: '+str(exc))
if img.ndim!=3 or img.shape[-1]!=3 or not np.isfinite(img).all():parser.error('有限の H×W×3 線形 RGB 画像が必要です')
out=args.output if args.output else args.input.parent;out.mkdir(parents=True,exist_ok=True);base=np.maximum(img,0)
if args.glare in ('off','both'):write_png(out/'eye_glare_off.png',encode(base,args.exposure))
scattered=apply_glare(base,args.amount) if args.glare in ('on','both') else None
if scattered is not None:write_png(out/'eye_glare_on.png',encode(scattered,args.exposure))
if args.glare=='both':
 write_png(out/'eye_glare_compare.png',np.concatenate([encode(base,args.exposure),encode(scattered,args.exposure)],axis=1));write_viewer(out/'viewer.html')
print('output',out.resolve(),'mode',args.glare,'amount',args.amount)
