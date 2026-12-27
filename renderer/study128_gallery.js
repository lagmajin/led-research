'use strict';
// Offline local file viewer. Figures refer to the named captures only.
const el=id=>document.getElementById(id), stage=el('picture');
const photos={
  dom:{name:'実写　Domdomegg',path:'Candle_flame_closeup.jpg',credit:'<a href="https://commons.wikimedia.org/wiki/File:Candle_flame_closeup.jpg">Domdomegg / Wikimedia Commons</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>'},
  wick:{name:'実写　Kreuzschnabel',path:'Candle_wick_and_flame_closeup.jpg',credit:'<a href="https://commons.wikimedia.org/wiki/File:Candle_wick_and_flame_closeup.jpg">Kreuzschnabel / Wikimedia Commons</a> · <a href="https://creativecommons.org/licenses/by-sa/3.0/">CC BY-SA 3.0</a>'}
};
const labels={
 't130-tea-photo':'屈折する紅茶','t130-silver-photo':'紅茶と一体の銀器','t130-light-photo':'吸収係数35%','t130-light-mid':'新表示・1,536 spp',
 't130-combined-photo':'追加計算・元の表示','t130-combined-mid':'追加計算・新しい表示','t130-combined-soft':'ハイライト圧縮・強','t130-combined-hard':'ハイライト圧縮・弱',
 't130-detail-old-photo':'変更前の接写','t130-detail-photo':'変更後の接写','cafe-ch-test-mid':'元の食卓・表示のみ変更',
 'cafe-ch-test-photo':'青紫の発光帯を1/10に変更','cafe-proof-before':'表示の基準','cafe-proof-core':'光学ぼけの試験','cafe-proof-transform':'光学ぼけ＋ACES 2.0','cafe-proof-print':'光学ぼけ＋ACES 2.0＋3200 K',
 'time-independent':'独立乱数　80秒以内','time-ldsampler':'低偏差列　80秒以内',
 'cafe-unbound-photo':'深度の上限なし　1,536 spp','cafe-rr-ref-photo':'深度の上限なし　8,192 spp',
 'cafe-rr-ref-unsmoothed':'8,192 spp　上限なし・ノイズ処理前','depth-loss':'深度24で失う輝度の割合',
 'cafe-unbound-original':'従来の表示　散乱処理なし','cafe-unbound-aces-fixed':'ACES 2.0　同じ露出','cafe-unbound-aces-grey':'ACES 2.0　中間灰を揃える',
 'cafe-ref-photo':'8,192 spp　ノイズ処理後','cafe-ref-unsmoothed':'8,192 spp　未処理',
 'budget-64':'64 spp　ノイズ処理後','budget-256':'256 spp　ノイズ処理後',
 'resid-raw-1536':'1,536 spp　処理前の絶対差','resid-den-1536':'1,536 spp　処理後の絶対差',
 'cafe-fine-photo':'全景　形状・釉薬・配置の更新後','cafe-photo':'全景　元の食器','cafe-edges-photo':'食器とパンの細分化',
 'cafe-glaze-photo':'金彩・粗さと液面の縁','cafe-off-photo':'ろうそく消灯','cafe-point-photo':'点光源　1930 K',
 'cafe-small-photo':'光度を保った高さ2 mmの光源','cafe-fine-unsmoothed':'更新後　ノイズ除去前','cafe-fine-noscatter':'更新後　散乱なし',
 'arrangedrt-photo':'最初の配置　窓と本棚','cafe-fine-veil':'更新後　撮像系の感度試験',
 'macro-base-xyz-photo':'すすと黒い芯','macro-field-xyz-photo':'低温部・赤熱した芯と発光帯',
 'macro-field-photo':'BT.2020で非負化','macro-still-photo':'実写HDR　直線の芯',
 'macro-bent-photo':'実写HDR　曲がった芯','macro-narrow-photo':'実写HDR　炎の半径80%',
 'macro-bent-ideal':'接写　光学処理なし','macro-bent-psf':'接写　測定PSF','macro-bent-veil':'接写　測定PSFと迷光',
 'macro-bent-unsmoothed':'接写　ノイズ除去前','macro-base-xyz-limited':'明部を素通し','macro-narrow-veil':'半径80%　撮像系の感度試験',
 'control-baseline':'127の再描画','control-bevel':'角の面取り','control-texture':'面取り＋色柄',
 'control-normal':'色柄＋法線マップ','control-polish':'色柄＋反射特性','control-finish':'色柄＋法線＋反射特性',
 'control-baseline-clip-first':'負値を先に切る','control-baseline-wb':'色順応を先に行う','control-finish-wb':'仕上げ後　色順応あり'
};
for(const [k,p] of Object.entries(photos))labels[k]=p.name;
const src=k=>photos[k]?'local-data/study128/'+photos[k].path:'output128/'+k+'.png';
const groups=[
 ['食器と蝋',[
 ['review130','修正前と修正後','cafe-ch-test-photo','t130-combined-mid','b','光が通る場所を見比べる','液体、銀器と表示を変更。Bは紅茶の周辺だけ追加計算。個別の効果は各比較で確認できます。','1,536 spp','全景の標本数。露出・構図・炎・蝋は固定。液体の吸収と銀の粗さは仮定です。'],
 ['wax130','蝋の明るい部分','cafe-ch-test-photo','cafe-ch-test-mid','split','同じHDRで明部だけを圧縮','「蝋と芯」で確認。明るい成分を対数で圧縮。光源の出力や蝋の散乱は共通です。','1,045 → 0 画素','蝋の矩形内でRGBすべてが245以上。上部の明暗差はまだ小さく、白域の縮小だけでは細部の回復を保証できません。'],
 ['tea130','液面だけ変更','cafe-ch-test-photo','t130-tea-photo','split','茶の深さと器の内壁','不透明な表面から、屈折率1.333の境界と波長別吸収に変更。カップの奥の縁と液面中央が変化します。','2.04% → 34.79%','平滑な空気・水界面で入射角0°と80°の理論反射率。'],
 ['silver130','スプーンだけ変更','t130-tea-photo','t130-silver-photo','split','一体の柄と縁の映り込み','銀の分光材質は共通。継ぎ目を閉じ、受け皿を避けて5 mm移動。GGXの粗さを0.064から0.021に変更。','1.96 mm','受け皿外周と銀器の投影半径から推定した隙間。'],
 ['brew130','紅茶の濃淡','t130-silver-photo','t130-light-photo','split','吸収だけを変える','同じ光源・液面・カメラで、Bは全波長の吸収係数を35%に。カップ内側の見え方を確認できます。'],
 ['samples130','液面の追加計算','t130-light-mid','t130-combined-mid','split','明るい点は収束したか','Bは液面を含む320×128画素に32,768 spp追加。両方に同じ現像を適用。生のHDRには強い外れ値が残ります。'],
 ['detail130','食器の接写','t130-detail-old-photo','t130-detail-photo','b','液面と銀器の近接撮影','共通の近接カメラで再描画。元の表示変換を使い、形状と材質の変更を確認。液面の点状ノイズも評価対象です。','768 spp','別のカメラ位置からの撮影です。']
 ]],
 ['食卓',[
 ['ch','芯の紫の帯','cafe-unbound-photo','cafe-ch-test-photo','b','紫の帯が残る原因','「蝋と芯」で拡大。431 nm付近の発光強度の仮定を1/10に変更。ほかは同じ1,536 spp。白飛びは両方とも1,045画素残ります。','82 → 15 画素','芯付近で赤と青がともに緑を51階調超上回る画素。実測校正は未了。'],
 ['proof','光学ぼけと表示','cafe-proof-before','cafe-proof-transform','split','輪郭の改善と白飛び','同じ8,192 spp。Bは630 nmの測定PSFを仮の縮尺で全色に適用し、広いハローを外してACES 2.0で表示。下の選択欄で光学ぼけだけの段階も確認できます。','16.53 → 23.05%','蝋の領域でRGB全てが245階調相当以上の割合。白飛びが増えるため標準には採用しません。'],
 ['table','仕上げの前後','cafe-photo','cafe-fine-photo','b','近くの器と布に注目','点灯、露出、構図は共通。取っ手と縁の細分化、釉薬と金彩、紅茶の液面、ナプキンとパンくずを順に変えました。左右キーでも比較できます。','1,536 spp','各画像の総サンプル数。背景と環境光はComfy Caféの実写HDR。'],
 ['edge','輪郭だけを変更','cafe-photo','cafe-edges-photo','split','取っ手の折れを減らす','元の頂点とUVを保ち、法線で補った中点を2回追加。新しい形に合わせて皿との接触位置も再計算しました。ポットの形状の細部は推定です。','29.16 → 7.29 mm','ポット本体の最長辺。陶器部分の体積変化は−0.40%。'],
 ['glaze','金彩と液面','cafe-edges-photo','cafe-glaze-photo','split','光源の映り方を変える','金属度と粗さのマップを使い、カップの内側に沿う液面の盛り上がりを加えました。表面張力は水の近似で、茶の吸収スペクトルは未測定です。','2.7 mm','液面の変化を表す毛管長の仮定。'],
 ['cloth','布のしわとパンくず','cafe-glaze-photo','cafe-fine-photo','split','反復を減らす','皿に沿う均一な散布をやめ、パンの両端からこぼれたように小さくまとめました。布は皿の足元だけを平らにしています。配置は演出で、布の動力学は解いていません。'],
 ['arrange','構図の見直し','arrangedrt-photo','cafe-fine-photo','pair','何がまだ作り物に見えるか','Aではそれぞれが離れ、棚の本が整列しています。Bは実写HDR環境でカメラ、光源、材質、配置も変えた総合比較。因果の検証には上の個別比較を使います。']
 ]],
 ['光と影',[
 ['light','消灯と点灯','cafe-off-photo','cafe-photo','split','光源の影響はどこまで届くか','中央のテーブル、ポット左面、カップの影を比べてください。露出と白色点は固定。消灯時には炎の吸収も外しています。','0.115 → 1.218 cd/m²','ポット左面の領域平均。現像前の分光レンダリングから換算。'],
 ['point','点光源と炎','cafe-point-photo','cafe-photo','split','燭台の奥にある影','Aは水平光度を合わせた1930 Kの点光源。直視できる炎はありません。Bは高さ32 mmの体積光源。サイズ、配光、スペクトルが異なります。','5.9 → 44.6 px','消灯成分を引いた机上の明暗の90–10%幅。'],
 ['scale','配光を保って縮小','cafe-small-photo','cafe-photo','split','発光面の大きさと影','Aは光源中心を固定し、芯を含む高さを32 mmから2 mmへ縮め、放射輝度を256倍にした仮想光源です。浮いて見えるのはこの対照だけの設定です。','6.48 → 44.64 px','机上の明暗の90–10%幅。ブロック再標本化による95%区間はAが6.34–6.62、Bが34.20–55.71画素。方向ごとの分光光度は同じです。'],
 ['denoise','ノイズ処理の前後','cafe-fine-unsmoothed','cafe-fine-photo','split','影の粒と細かい模様','XYZのまま明暗2つの範囲をそれぞれOptiXで処理します。明るい蝋と暗い食器の両方で、ノイズと消えてしまう模様を見比べてください。物理量の計算には元のHDRを使います。'],
 ['roomlens','撮像系の感度試験','cafe-fine-ideal','cafe-fine-veil','split','撮像系が変わると','Aは薄レンズまで。Bには630 nmで測った別の撮像系のPSFを全色に適用し、別機種の迷光量を参考に広域成分を混ぜました。比較用の仮定です。']
 ]],
 ['収束',[
 ['budget80','同じ時間枠','time-independent','time-ldsampler','split','仕上げ後に順位が逆転','80秒以内で完了した描画を使用。独立乱数1,216 spp、低偏差列1,360 spp。処理前の誤差は2.02から1.74階調に低下。','1.15 → 1.43 階調','OptiX処理後の全画面平均絶対差。別の乱数の8,192 spp未処理画像が参照です。'],
 ['depth','光路の打ち切り','cafe-fine-photo','cafe-unbound-photo','split','蝋の奥まで光が届いているか','どちらも1,536 spp。Aは深度24で打ち切り、Bは打ち切り上限を外し、確率的な継続だけを残しました。「蝋と芯」で蝋の中段を拡大できます。','0.069% / 28.57%','Aで失われた線形輝度。左の値は全画面、右は蝋の中段。別の32,768 spp部分描画では中段30.53%でした。'],
 ['loss','失われた光の位置','cafe-unbound-photo','depth-loss','b','長い光路が効く場所','4×4画素ごとに元のHDRの輝度を合計して比較。黒は欠落なし、白は40%以上の欠落です。少数の明るい経路の影響が大きく、白い点がすべて安定した信号とは限りません。','29.15–31.81%','蝋の中段を別の乱数で32,768 spp再計算したときの打ち切りによる暗さの95%推定区間。'],
 ['aces','表示変換の比較','cafe-unbound-original','cafe-unbound-aces-grey','split','表示変換で色が変わる','同じ線形HDRから光学処理を外して比較。BはACES 2.0のSDR 100 nit出力で、18%グレーがAと同じ表示値になるよう露出を調整しました。同じ露出も下の画像欄から選べます。','85 → 12 画素','芯の付近で、赤と青が共に緑より51階調超高い画素数。蝋の白い部分は増えます。色の正しさを保証する指標ではありません。'],
 ['many','サンプル数と仕上がり','cafe-fine-photo','cafe-ref-photo','split','サンプルを増やすと何が残るか','同じ撮影条件、別の乱数で1,536 sppと8,192 sppを描画。両方に同じノイズ処理を掛けています。蝋の根元や細い金彩を拡大して比べられます。','70.9 秒 / 357.9 秒','各描画区間の合計。GPUのほかの負荷が異なり、準備・現像は含みません。'],
 ['compare-raw','処理前を比べる','cafe-fine-unsmoothed','cafe-ref-unsmoothed','split','蝋の中のばらつき','1,536 sppと8,192 sppを同じ露出で表示。全体の差が小さくても、散乱と屈折を重ねる蝋には点状のノイズが残っています。画像はどちらも現像済みで、ノイズ除去だけを切りました。','1.86 / 21.20 階調','全体と蝋の領域での平均絶対差。明暗は8ビット表示相当に換算。'],
 ['map','誤差の位置','resid-raw-1536','resid-den-1536','split','ノイズ除去でどこが変わるか','独立な8,192 sppの未処理画像との差です。Aは1,536 sppの処理前、Bは処理後。RGBの絶対差を平均し、0階調を黒、16階調以上を白にしました。','1.86 → 1.13 階調','全画面の平均絶対差。参照自体にもノイズがあります。蝋の領域では21.20から12.40階調へ。'],
 ['few','64と256 spp','budget-64','budget-256','split','短い描画で残るもの','先頭の2回と8回をそれぞれ合算して同じXYZノイズ除去を掛けました。金縁には点状の輝きがあり、木の広い面とは挙動が異なります。','4.01 → 3.30 階調','カップの縁と液面を含む領域で、別の8,192 sppの未処理画像と比べた平均絶対差。']
 ]],
 ['炎の接写',[
 ['char','黒い芯と赤熱した芯','macro-base-xyz-photo','macro-field-xyz-photo','split','炎の下の暗部を見る','すすの熱放射に加え、蒸気域のすすを減らし、芯の熱放射と仮想のCH*発光帯を追加。発光の色が変わる境界はまだ滑らかすぎます。','1.269 → 1.198 cd','水平光度を数値積分。CH*の絶対強度は仮定です。'],
 ['bend','直線と曲がった芯','macro-still-photo','macro-bent-photo','b','芯の先で光路が終わる','曲がった芯の表面温度と形状を仮定。炎の手前から、最初に芯と交わる位置までを積分しました。背景にはWarm Barの実写HDRを使っています。','2,048 spp','各画像のサンプル数。ここからの実写HDR条件では発光帯の強度を基準の22%と仮定。'],
 ['width','炎の幅','macro-bent-photo','macro-narrow-photo','split','発光域を細くすると','Bではすすと青い発光帯の水平方向の半径を80%にしました。芯の太さ、軸の高さ、撮影条件は固定です。明るさを後で合わせていません。','1.200 → 0.779 cd','正面の水平光度。画像の明部の幅は蝋の直径の0.45倍から0.35倍へ。'],
 ['lens','実測PSFと迷光','macro-bent-ideal','macro-bent-veil','split','レンズで埋まる暗部','Aは薄レンズまで。Bは実験103の測定PSFと迷光の感度試験です。下の選択欄でPSFだけにも切り替えられます。同じレンズの校正ではありません。','0.93 → 20.67','芯の根元の8bit表示輝度の中央値。PSFだけの場合は9.70。'],
 ['xyz','狭い発光帯と色域','macro-field-photo','macro-field-xyz-photo','split','広い色域でも負値は生じる','Aは色順応後のBT.2020で負値を切ってノイズ除去。Bは色順応前のXYZで処理。色の違いが小さく見えても、線形値を測ると誤差が現れます。','3.35 → 1.00 倍','青い部分の平均Y。色順応後、ノイズ処理前の符号付きHDRを基準とする比。']
 ]],
 ['実写',[
 ['photo','炎と蝋の比率','dom','macro-narrow-veil','pair','異なる試料で形の傾向を比べる','Aは実写、Bは半径80%の感度試験に光学処理を加えたものです。芯の根元の暗さ、蝋の縁の透け、発光面の左右対称性が異なります。同一露出・同一個体の照合ではありません。','0.34 / 0.35','明部の最大幅÷蝋の直径。右の数値は追加の測定PSFを適用する前。'],
 ['wick','芯と溶けた蝋','wick','macro-bent-photo','pair','細部の残る課題','実写では炭化した繊維と蝋の鋭い不整形な縁が見えます。モデルの芯は丸い線分をつないだもので、先端の温度や燃えかすのばらつきは未検証。画角も異なります。']
 ]],
 ['OLED再検証',[
 ['oled','127の初期状態と仕上げ','control-baseline','control-finish','split','CGらしさを分けて調べる','元のOLED光源と実験用の色票を保ち、形状と材質だけを変更。球や色票の整列は残るため、素材だけで写真に近づく範囲も見えます。','1,024 spp','各条件の総サンプル数。従来の表示変換を共通に使用。'],
 ['bevel','面取り','control-baseline','control-bevel','split','角の見え方','硬い角を0.75–6 mmの曲面に変更。小さい物体ほど輪郭や接触影が変わります。','30.12%','箱の周辺における線形Yの変化量。元の領域平均で正規化したRMS推定。'],
 ['normal','壁面の細かな陰影','control-texture','control-normal','split','色柄に法線を追加する','壁の左側で、画像の細かな明暗を別seedの二組に分けて相関から推定。ノイズの振幅を材質の模様として数えないようにしました。','0.45 → 1.74%','壁の細部のRMS推定。光沢だけを追加した場合は0.44%。'],
 ['gloss','反射特性','control-texture','control-polish','split','同じ色柄で光沢だけを変更','拡散面を粗さマップ付きの反射モデルに変更。表面の向きは固定しています。机には広い明暗の変化が出ます。'],
 ['wb','色順応の順番','control-baseline-clip-first','control-baseline-wb','split','表示する前の負値','同じ線形HDRに同じ3500 Kの色順応を適用しました。AはRGBの負値を先に捨てます。Bは色順応の後まで保ちます。','2.17%','少なくとも1色で5階調以上変わる画素の割合。最大36階調。']
 ]]
];
labels['cafe-fine-ideal']='更新後　光学処理なし';
const all=groups.flatMap(([group,items],g)=>items.map(v=>({group,g,v})));
let current,scale=1,dx=0,dy=0,boundary=.46,drag;
const picks=[el('pa'),el('pb')];
for(const select of picks)for(const [key,label] of Object.entries(labels))select.add(new Option(label,key));
function pressed(target,val){for(const b of target.querySelectorAll('button'))b.setAttribute('aria-pressed',String(b.dataset.value===val))}
function view(v){stage.dataset.view=v;pressed(el('view'),v);if(v==='pair')zoom(1)}
function edge(n){boundary=Math.min(.99,Math.max(.01,n));stage.style.setProperty('--x',(100*boundary)+'%')}
function zoom(z,x=0,y=0){
 const ratio=Math.min(12,Math.max(1,z))/scale;
 scale*=ratio;
 dx=dx*ratio+x*(1-ratio);dy=dy*ratio+y*(1-ratio);
 if(stage.dataset.view==='pair'&&scale>1)view('b');
 pan(dx,dy);el('zoomLabel').textContent=Number(scale.toFixed(1))+'×';
 stage.classList.toggle('zoom',scale>1)
}
function pan(x,y){
 const cap=(v,d)=>Math.min(d,Math.max(-d,v));
 dx=cap(x,(scale-1)*stage.clientWidth/2);dy=cap(y,(scale-1)*stage.clientHeight/2);
 stage.style.setProperty('--moveX',dx+'px');stage.style.setProperty('--moveY',dy+'px');stage.style.setProperty('--scale',scale)
}
function button(label,value,fn){
 const b=document.createElement('button');b.type='button';b.dataset.value=value;b.textContent=label;b.onclick=fn;return b
}
function focusOn(x,y,z){
 if(stage.dataset.view==='pair')view('split');
 const sx=stage.clientWidth,sy=stage.clientHeight;
 const fit=Math.min(sx/1920,sy/1080);
 zoom(Math.min(12,Math.max(1,z/fit)));
 pan((960-x)*fit*scale,(540-y)*fit*scale);
 edge(.50)
}
function landmarks(a,b){
 const dest=el('details');dest.replaceChildren();
 let hints=[];
 const sameSeries=re=>[a,b].every(k=>re.test(k));
 if(sameSeries(/^t130-detail/)){
  hints=[['液面',640,270,1.8],['銀器',1190,945,1.8]];
 }else if(sameSeries(/^(cafe|budget|resid|depth|time|t130)-/)){
  hints=[['蝋と芯',794,147,2.4],['紅茶',1060,745,3.3],['銀器',1330,984,2.3],['燭台の影',951,607,3.4],['カップの縁',1088,745,2.2],['ポットの取っ手',1659,629,2.2],['皿と布',319,870,1.6]];
 }else if(sameSeries(/^macro-/))hints=[['芯の先',903,622,2.5],['発光帯',885,668,2.5],['蝋の縁',914,704,2.1]];
 else if(sameSeries(/^control-/))hints=[['左の壁',142,448,2.2],['箱の角',920,717,2.6],['天井の発光面',674,99,1.7]];
 for(const [name,x,y,z] of hints)dest.append(button(name,name,()=>focusOn(x,y,z)))
}
function plot(key){
 const box=el('chart');box.replaceChildren();
 const data=window.studyProfiles;
 if(!data||!['point','scale','light'].includes(key))return;
 const pair=key==='scale'?[3,2]:key==='light'?[0,2]:[1,2];
 const rows=pair.map(n=>data.lines[n].map((v,i)=>key==='light'?v:v-data.lines[0][i]));
 const top=Math.max(.01,...rows.flat())*1.06;
 const colours=['#9ecef2','#efc68a'];
 let svg='<svg viewBox="0 0 310 153" role="img" aria-label="机上の行ごとの平均輝度"><g font-size="11" fill="#c6c8c3">';
 for(let j=0;j<=2;j++){
  const y=120-j*49;
  svg+='<path stroke="#41443c" d="M39 '+y+'h259"/><text x="0" y="'+(y+4)+'">'+(j*top/2).toFixed(3)+'</text>'
 }
 for(const [j,r] of rows.entries()){
  const pts=r.map((v,i)=>(39+i*259/(r.length-1)).toFixed(2)+','+(120-98*v/top).toFixed(2)).join(' ');
  svg+='<polyline fill="none" stroke-width="1.4" stroke="'+colours[j]+'" points="'+pts+'"/><text fill="'+colours[j]+'" x="'+(248+32*j)+'" y="12">'+(j?'B':'A')+'</text>'
 }
 box.innerHTML=svg+'<text x="39" y="12">cd/m²</text><text x="39" y="140">554</text><text x="137" y="140">行番号</text><text x="278" y="140">673</text></g></svg>';
 const cap=document.createElement('figcaption');
 cap.textContent='机上の幅58画素の平均。'+(key==='light'?'':'消灯分を差し引いた値。')+'「燭台の影」で測定位置を拡大できます。';
 box.append(cap)
}
function load(){
 const [a,b]=picks.map(x=>x.value);
 const [key,label,left,right,defaultView,title,desc,stat,unit]=current.v;
 const same=a===left&&b===right;
 el('missing').hidden=true;
 for(const [id,name] of [['a',a],['b',b]]){
  const img=el(id);img.onerror=()=>el('missing').hidden=false;img.alt=labels[name];img.src=src(name);el('l'+id).href=src(name);
 }
 el('claim').textContent=same?title:'選択した画像の比較';
 el('detail').textContent=same?desc:'画像の設定を変更しています。右の比較項目を選び直すと、条件がそろった組み合わせと検証値に戻ります。';
 el('topic').textContent=current.group+'　/　'+(same?label:'自由比較');
 el('fact').textContent=same&&stat?stat:'';
 el('unit').textContent=same&&unit?unit:'';
 landmarks(a,b);plot(same?key:'');
 el('source').innerHTML=[a,b].filter(k=>photos[k]).map(k=>photos[k].credit).join('<br>');
 if(!same&&[a,b].some(k=>photos[k]))view('pair')
}
function choose(item){
 current=item;
 const [key,,left,right,defaultView]=item.v;
 const area=el('cases');area.replaceChildren();
 for(const step of all.filter(s=>s.g===item.g)){
  const [id,name,,pic]=step.v;
  const b=button(name,id,()=>choose(step));
  const im=new Image();im.alt='';im.src=src(pic).replace(/\.png$/,'-sm.png');b.prepend(im);area.appendChild(b)
 }
 pressed(document.querySelector('nav'),String(item.g));pressed(area,key);
 picks[0].value=left;picks[1].value=right;
 view(defaultView);edge(.46);zoom(1);load();
 if(location.hash!=='#'+key)history.replaceState(null,'','#'+key)
}
groups.forEach(([name],i)=>document.querySelector('nav').append(button(name,String(i),()=>choose(all.find(s=>s.g===i)))));
for(const b of el('view').querySelectorAll('button'))b.onclick=()=>view(b.dataset.value);
for(const [i,p] of picks.entries())p.onchange=()=>{load();if(stage.dataset.view!=='pair'&&stage.dataset.view!=='split')view(i?'b':'a')};
el('reset').onclick=()=>zoom(1);el('in').onclick=()=>zoom(scale*1.6);el('out').onclick=()=>zoom(scale/1.6);
el('native').onclick=()=>{
 if(stage.dataset.view==='pair')view('b');
 const img=el(stage.dataset.view==='a'?'a':'b');
 zoom(Math.max(img.naturalWidth/stage.clientWidth,img.naturalHeight/stage.clientHeight)/devicePixelRatio)
};
el('fs').onclick=()=>document.fullscreenElement?document.exitFullscreen():stage.requestFullscreen();
function point(e){const r=stage.getBoundingClientRect();return [e.clientX-r.x-r.width/2,e.clientY-r.y-r.height/2]}
stage.addEventListener('pointerdown',e=>{
 if(e.target.closest('button'))return;
 const [x,y]=point(e),w=stage.clientWidth;
 drag={x,y,dx,dy,line:stage.dataset.view==='split'&&(scale===1||Math.abs(x-(boundary-.5)*w)<22)};
 stage.setPointerCapture(e.pointerId);if(drag.line)edge(x/w+.5)
});
stage.addEventListener('pointermove',e=>{
 if(!drag)return;
 const [x,y]=point(e);if(drag.line)edge(x/stage.clientWidth+.5);else pan(drag.dx+x-drag.x,drag.dy+y-drag.y)
});
stage.onlostpointercapture=()=>drag=null;
stage.ondblclick=e=>{if(!e.target.closest('button'))zoom(scale===1?2.5:1,...point(e))};
stage.addEventListener('wheel',e=>{if(e.ctrlKey||stage.dataset.view==='pair')return;e.preventDefault();zoom(scale*Math.exp(-e.deltaY*.002),...point(e))},{passive:false});
window.addEventListener('keydown',e=>{
 if(e.ctrlKey||e.metaKey||e.altKey||e.target.tagName==='SELECT')return;
 const k=e.key.toLowerCase();
 if(k==='a'||k==='b')view(k);
 if(k==='arrowleft'||k==='arrowright'){e.preventDefault();view('split');edge(boundary+(k==='arrowleft'?-.02:.02))}
 if(k==='0'||k==='escape')zoom(1);
 if(k==='+'||k==='=')zoom(scale*1.6);if(k==='-')zoom(scale/1.6)
});
choose(all.find(s=>s.v[0]===location.hash.slice(1))||all[0]);
