# 109 低圧ナトリウム灯の波長抽選と水たまり

分類 C・D・E。タグ ガス放電、分光 → XYZ → RGB、空間配光・面積光源・近接場。

## 問い

波長の抽選を低圧ナトリウム灯の輝線付近に集中させ、光輸送の期待値を保ちながら水たまりの点状ノイズを減らせるか。全波長に寄与する環境光がある条件も残す。

## 前提

実験108と同じ屋外・LICA実測相対分光・GR 100一断面からの配光近似・仮定した夜景HDR・水の誘電体境界。配光と実測照度が同じ器具の完全な組は[探索記録](../../../research/109-lps-luminaire-data.md)のとおり未発見で、照度の実測検証ではない。

Mitsuba CUDA spectral の元のカメラ波長抽選は一様な潜在変数 u∈[0,1) を4波長に変換する。重点対象 B は変換後の4波長のいずれかが概ね587〜593 nmに入る4区間で、それぞれ潜在変数幅 w=0.020610104、開始 0.154317743+k/4、k=0,1,2,3。境界の外側と内側は renderer/sodium109_wavelength_check.py で確認。カメラをラップし、25%は元の一様分布、75%は4区間の一様分布から u を提案する。元の4波長変換と光路・材質は変えず、返る重みを提案密度 q(u) で割る。独立した4パスで求めた線形RGBの輝度Y=(0.2126729,0.7151522,0.0721750)に対して検証。光源・路面は固定し、16,384 sppの結果でフルHDの画像も作る。

## 証明

q(u)=0.25+0.75·1_B(u)/(4w)。Bの長さは4wなので ∫q du=1、かつ q≥0.25。各潜在標本に対する4波長シフト、光路抽選、画素フィルタを合わせた寄与を F(u,ξ) とすると、他の乱数 ξ の分布を変えない限り E_q[F(u,ξ)/q(u)]=∫F(u,ξ)du dP(ξ)。従来の一様 u と同じ期待値であり、狭帯域外も除外されない。4波長の標本同士が独立である必要はない。これは実数演算の期待値の証明で、有限精度のビット一致や分散低下を保証しない。

分散は ∫F²/q−(∫F)² で決まり、重点区間以外に寄与が多い場合は増える。OptiXのノイズ除去と表示色域変換は非線形の別処理で、上記の不偏性には含まれない。比較値は未処理の線形画像から求めた。

## 数値検証

check.py の前半は固定seed・60万標本の仮想関数で積分値と標準誤差を確認。後半はRTX 4070 Ti・1920×1080の測定記録から再計算した値。waterは中央光線が水面に当たる70,911画素、otherは残り。4パスの画素別標本分散から平均画像の標準誤差を推定し、その領域RMSと95百分位を出す。secondsは4パスのGPU描画・配列化の合計で、シーン作成、保存、表示処理を含まない。guided_timeは描画時間を近づけるためサンプル数が異なる。数値はcheck.pyの出力。
```
base_mix band_width min_q max_q integral_q
0.250000 0.020610104 0.250000 9.347480 1.000000
integrand reference baseline_mean guided_mean baseline_stderr guided_stderr
narrow 0.042329496 0.042125235 0.042343085 0.000213643 0.000048274
flat 1.000000000 1.000000000 1.002965588 0.000000000 0.002115539
case spp seconds water_mean water_stderr_rms water_stderr_p95 other_stderr_rms
baseline4096 4096 37.094 1.97148305e-05 3.18131073e-05 6.03872638e-05 0.000892509338
guided4096 4096 40.619 1.96693297e-05 1.0346312e-05 1.93128117e-05 0.000226637719
guided_time 4352 38.154 1.97134896e-05 9.97428387e-06 1.85242433e-05 0.000216642396
baseline16384 16384 124.758 1.97231133e-05 1.56818931e-05 3.01034331e-05 0.000444383756
guided16384 16384 153.760 1.96520658e-05 5.08269996e-06 9.21842772e-06 0.000111901537
paired_water_mean_difference -4.5500778e-08 paired_stderr 3.4037472e-07
water_stderr_ratio_guided_to_baseline 0.325222
```

同じ4096 sppでは水面の標準誤差RMS比が0.325222。描画時間は従来37.094秒、重点抽選40.619秒。この測定では水面平均の対応差は推定標準誤差より小さいが、4パスだけでは微小な偏りや全画素の収束を証明できない。近い描画時間では37.094秒対38.154秒であり完全な同時間ではない。仮想の平坦な寄与は重点抽選で分散が生じ、逆効果の反例になる。

## 省略の効果

狭い波長域を多く抽選することで、この水面では同じ4096 sppで標準誤差RMSが約67.5%低下した。光路数や反射回数は減らしていない。密度評価と除算が増え、この試行の時間は約9.5%増加。必要な時間の短縮率を、この標準誤差の比だけから実測値として断定しない。

## 限界・次の問い

重点区間はLICAの狭帯域光源に対して固定。広帯域の光源や環境光が支配的な画素では分散が増えうる。カメラは通常のperspective、MitsubaのRGB波長変換と4波長シフトに依存し、別バージョンや薄レンズでの挙動は未検証。四つの独立パスだけでは珍しい高寄与や全画素の分散を安定推定できず、水面の鏡面・屈折経路そのものも重点化していない。OptiX表示には色域変換と推定誤差がある。光源分光が時変・混在する場合の自動提案と長い独立試行が次の課題。

## 再生成

実験108の素材とLICAデータを用意し、比較用の従来結果も[実験108](../108-sodium-street/note.md)の手順で作成。出力先は未作成とする。

```
python renderer/outdoor_neon88.py --sodium108 sodium --puddle109 --width 1920 --height 1080 --spp 1 --output renderer/output109-mask
python renderer/outdoor_neon88.py --sodium108 sodium --sodium109 --width 1920 --height 1080 --spp 1024 --batch 32 --passes 4 --seed 11001 --output renderer/output109-guided-4096
python renderer/outdoor_neon88.py --sodium108 sodium --sodium109 --width 1920 --height 1080 --spp 1088 --batch 32 --passes 4 --seed 12001 --output renderer/output109-guided-time4352
python renderer/outdoor_neon88.py --sodium108 sodium --sodium109 --width 1920 --height 1080 --spp 4096 --batch 32 --passes 4 --seed 11101 --output renderer/output109-guided-16384
python renderer/sodium109_wavelength_check.py
python renderer/sodium109_stats.py
python renderer/sodium109_view.py
```
