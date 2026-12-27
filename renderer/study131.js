'use strict';
const $=id=>document.getElementById(id),url=n=>'output128/q131-'+n+'.png';
const tabs=(id,data,fn,def=0)=>{
 data.forEach(([label,...v],i)=>{
  const button=document.createElement('button');
  $(id).append(button);button.textContent=label;
  button.onclick=()=>{for(const el of $(id).children) el.setAttribute('aria-pressed',String(el===button));fn(...v)};
 });
 $(id).children[def].click();
};
function edge(x){
 $('slider').value=x;$('frame').style.setProperty('--x',x+'%');
 $('marker').hidden=(+x===0||+x===100);
}
$('slider').oninput=e=>edge(e.target.value);
for(const btn of document.querySelectorAll('[data-x]'))btn.onclick=()=>edge(btn.dataset.x);
for(const id of ['a','b']){
 const canvas=$('c'+id);canvas.width=320;canvas.height=128;canvas.style.cssText='display:block;width:100%;image-rendering:pixelated';
 $(id).onload=()=>canvas.getContext('2d').drawImage($(id),912,672,320,128,0,0,320,128);
}
const fmt=n=>n.toLocaleString('ja-JP'),show=v=>(1e6*v).toFixed(3);
tabs('nav',[
 ['全景＋液面','full','photo','全景90秒＋局所48秒','液面を含む320 × 128画素に同じ追加時間を配分。全景と追加分を標本数で重み付けしてから現像しました。'],
 ['全景のみ','race','photo','各90秒の描画','光源への直線接続を保ち、Bは器の内側で屈折方向を見積もって抽選。全景の両方にOptiXと同じ階調変換を適用しています。'],
 ['全景・処理前','race','raw','ノイズ除去前','同じ90秒の線形HDR。ノイズ除去をせず露出と階調だけを揃えました。'],
 ['追加後・処理前','full','raw','局所を追加した後','明るい点と液面の奥の帯を確認してください。見た目が滑らかでも、少数の強い光路が平均を動かします。'],
 ['全景の分割差','race','diff','同じ方法の中で比較','各方式を偶数・奇数ブロックに分け、線形Yの絶対差を共通の尺度で表示。白は25 × 10⁻⁶以上です。'],
 ['追加後の分割差','full','diff','追加計算後の差','液面の矩形外は全景の標本をそのまま維持。共通の尺度で線形Yの絶対差を表示。']
],(g,k,t,d)=>{
 $('title').textContent=t;$('desc').textContent=d;$('counts').replaceChildren();
 for(let i=0;i<2;i++){
  const name=g+i,rec=study[g]['q131-'+name],img=url(name+'-'+k);
  $(i?'b':'a').src=img;$(i?'right':'left').href=img;
  const e=document.createElement('div');
  const sec=g==='race'?rec.seconds.reduce((x,y)=>x+y,0):rec.seconds;
  e.textContent=(i?'B　':'A　')+sec.toFixed(2)+' 秒　'+fmt(rec.full||rec.spp*rec.blocks)+(rec.crop?' ＋ '+fmt(rec.crop):'')+' spp';
  $('counts').append(e);
 }
 edge(50);
});
$('measures').innerHTML='<tr><th>領域と方式</th><th>平均輝度</th><th>差の中央値</th><th>平均絶対差</th><th>差の上位1%境界</th><th>最大差</th></tr>'+
 ['race','full'].flatMap(g=>[0,1].map(i=>{
  const v=study[g]['q131-'+g+i].tea;
  return '<tr><td>'+(g==='race'?'全景':'局所追加')+(i?' B':' A')+'</td>'+['mean','med','split','tail','peak'].map(k=>'<td>'+show(v[k])+'</td>').join('')+'</tr>';
 })).join('');
tabs('routes',[
 ['合計','all','すべてを合計した輝度。'],
 ['液面から炎','surface','炎からカメラへ逆にたどった最初の区間の相手が液面近傍にある経路。位置で分類しており、厳密な屈折回数は未分類です。'],
 ['その他の炎ヒット','other','液面近傍からの経路を除いた、光線が炎の発光形状へ到達する成分。'],
 ['炎への直接接続','nee','光源を明示的に選んで接続する成分。カメラから途中までの間接反射も含みます。'],
 ['環境光','env','炎の放射だけを無効化し、炎の吸収と周囲の形状は保持。']
],(k,d)=>{
 for(let i=0;i<2;i++)$(i?'rb':'ra').src=url(k+i+'-view');
 $('about').textContent=d+'　平均絶対差（×10⁻⁶）　'+study.routes.map(x=>show(x.types[k].split)).join(' → ');
},1);
let material=2, angle='photo';
function spoon(){const path=url(angle==='patch'?'polish'+material+'-view':'macro'+material+'-'+angle);$('spoon').src=path;$('enlarge').href=path}
tabs('angle',[['接写','photo'],['接写・処理前','raw'],['全景の切り出し','patch']],v=>{angle=v;spoon()});
tabs('silver',[['等方',0],['方向あり',1],['研磨むら',2]],i=>{material=i;spoon()},2);
const X=x=>40+(x-360)*1.23,Y=y=>196-176*y,pts=(i,r=false)=>(r?[...study.spectra].reverse():study.spectra).map(a=>X(a[0])+','+Y(a[i])).join(' ');
$('plot').innerHTML=[0,.5,1].map(y=>'<path d="M40 '+Y(y)+'H508" stroke="#52575b"/><text x="2" y="'+(Y(y)+4)+'" fill="#ccc">'+y*100+'%</text>').join('')+
 [360,460,560,660,740].map(x=>'<text x="'+X(x)+'" y="221" text-anchor="middle" fill="#ccc">'+x+(x===740?' nm':'')+'</text>').join('')+
 '<polygon fill="#384e56" points="'+pts(2)+' '+pts(4,true)+'"/><polyline fill="none" stroke="#efb374" stroke-width="2.5" points="'+pts(1)+'"/>';
