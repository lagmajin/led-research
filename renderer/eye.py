from pathlib import Path
import argparse
import struct
import zlib
import numpy as np

HERE=Path(__file__).resolve().parent

def blur(image,sigma):
    radius=int(np.ceil(4*sigma));x=np.arange(-radius,radius+1,dtype=float);g=np.exp(-.5*(x/sigma)**2);g/=g.sum();kernel=np.outer(g,g)
    h,w,c=image.shape;shape=(h+2*radius,w+2*radius);spectrum=np.fft.rfft2(kernel,s=shape)
    result=np.empty_like(image,dtype=float)
    for k in range(c):
        convolved=np.fft.irfft2(np.fft.rfft2(image[:,:,k],s=shape)*spectrum,s=shape)
        result[:,:,k]=convolved[radius:radius+h,radius:radius+w]
    return np.maximum(result,0)

def apply_glare(image,amount=.18):
    image=np.maximum(image,0)
    return (1-amount)*image+amount*(.65*blur(image,3)+.35*blur(image,14))

def encode(image,exposure=30.):
    x=np.clip(image*exposure,0,1);x=np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
    return np.uint8(np.clip(x,0,1)*255+.5)

def chunk(t,data):return struct.pack('>I',len(data))+t+data+struct.pack('>I',zlib.crc32(t+data)&0xffffffff)
def write_png(path,pixels):
    h,w,_=pixels.shape;raw=b''.join(b'\0'+row.tobytes() for row in pixels)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw,9))+chunk(b'IEND',b''))


def write_viewer(path):
    path.write_text('''<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>目の散乱の比較</title><style>body{background:#191919;color:white;font:16px sans-serif;text-align:center}img{max-width:95vw;max-height:78vh}button{font-size:18px;padding:10px 24px;margin:10px}</style><h1>目の散乱：オン／オフ</h1><button id="toggle">現在：オフ</button><p><img id="view" src="eye_glare_off.png" alt="室内レンダリング"></p><p>同じ露出。散乱の幅と強さは仮定した値です。</p><script>let on=false;const b=document.getElementById('toggle'),i=document.getElementById('view');b.onclick=()=>{on=!on;i.src=on?'eye_glare_on.png':'eye_glare_off.png';b.textContent=on?'現在：オン':'現在：オフ'}</script></html>''',encoding='utf-8')
