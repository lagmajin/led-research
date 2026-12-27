# 110 混合光と経年状態で波長抽選をどう選ぶか

分類 A・C・D・E。タグ ガス放電、分光 → XYZ → RGB、空間配光・面積光源・近接場。

## 問い

低圧ナトリウム灯向けの波長重点抽選は、白色LEDや環境光が混ざる場合も有効か。製品状態による光束変化を加えて同じシーンで比較できるか。

## 前提

実験109と同じ屋外。mixedでは片方の器具にLICA低圧ナトリウム灯の実測相対SPD、他方にAcuVivid白色LEDの実測相対SPDを使用。両方の初期光束は仮定の8575 lm、配光はGR 100資料の一断面を回転対称にした既存の近似で、LEDの実配光ではない。夜景HDR倍率0.00015は演出上の仮定。environmentでは両器具を消し、同じ環境光だけにする。実測スペクトルの取得元と権利上の注意は[実験108](../108-sodium-street/note.md)を参照。

可視380〜780 nmの分光レンダリング、CIE 1931 2°表、Mitsuba CUDA spectral。通常抽選の混合率 β=1、0.25、0.5、0.75 を baseline、focused、balanced、broad と呼ぶ。β=1は通常カメラ。β<1は残りを587〜593 nmに対応する潜在変数4区間に割当て、元のカメラの4波長シフトを維持して確率密度で重み補正する。全域に正の密度を残し、光路・材質・水面を変更しない。

製品状態は[DOEのBetaLED 200-Aの同一個体](https://www.energy.gov/sites/prod/files/2015/08/f25/gateway_i-35w_phaseII.pdf#page=20)の初期16,399 lm、約20,300 h後の清掃前11,341 lmと清掃後13,194 lmを白色LEDの光束比に移す。AcuVivid SPD・GR 100風形状は別製品であり、実物の経年再現や色・配光の測定検証ではない。清掃前後の差を汚れだけに帰属させない。SOX側は別途[Philips SOX 90 W仕様書](https://lampes-et-tubes.info/dlna/SOX_90W_EN.pdf#page=1)の5,000時間時の公称光束維持率90%を使用。これは測定個体の結果ではない。両者は独立した別の使用時間で、一つの器具の時系列に連結しない。色度・SPD形状・配光・カバーの汚れ模様は測定不足のため固定する。

## 証明

一様な潜在変数 u∈[0,1) で生成される4波長と光路全体の寄与を F(u,ξ) とする。輝線に対応する4区間の和集合 B、長さ p=4w、w=0.020610104 とすると qβ(u)=β+(1−β)1B(u)/p。β>0で全域に支持を持ち、∫qβdu=1。したがって E_q[F/qβ]=∫F du は通常抽選と同じ。4波長同士の独立性は不要。ただし有限標本・有限精度・非線形の画像処理はビット一致を保証しない。

仮想反例としてB内の寄与をr、外側を1と置けば、積分は pr+1−p、分散は p r²/[β+(1−β)/p]+(1−p)/β−(pr+1−p)²。分光構成で最小となるβが変わり、固定の重点抽選が全シーンで優れるとは限らない。

材質・幾何・照明以外が固定で、蛍光変換を扱わないとき、線形画像は I=I環境+Iナトリウム+I白色LED。白色側の放射を係数 g に変えた差は (g−1)I白色LED。これは積分の線形性であり、実器具の波長・方向別劣化が一様という証明ではない。

## 数値検証

まず固定seed・40万標本による理想化反例。以下はcheck.py出力。

    contrast beta analytic_integral analytic_variance MC_mean MC_variance
    1 1.00 1.00000000 0.00000000 1.00000000 0.00000000
    1 0.75 1.00000000 0.24520804 1.00041990 0.24503955
    1 0.50 1.00000000 0.84767676 0.99988952 0.84766204
    1 0.25 1.00000000 2.67905787 1.00312455 2.68563819
    5 1.00 1.32976166 1.21030390 1.32857000 1.20632477
    5 0.75 1.32976166 0.00002815 1.32976107 0.00002816
    5 0.50 1.32976166 0.38079287 1.33152043 0.38097028
    5 0.25 1.32976166 2.12246061 1.32701594 2.11730908
    25 1.00 2.97856998 43.57094043 2.98618000 43.72351832
    25 0.75 2.97856998 5.97357006 2.97627325 5.96901933
    25 0.50 2.97856998 0.81173460 2.98039125 0.81146183
    25 0.25 2.97856998 0.31056808 2.97877889 0.31071867

各シーン・方法をフルHD、512 spp×8独立パス、同じseedで比較。水面70,911画素、青色板4,770画素、空92,849画素、ナトリウム灯面292画素、白色灯面665画素を中央光線の交点で選ぶ。標準誤差RMSは各画素の8パス標本分散を平均画像の誤差に換算し領域RMSにしたもの。secondsはRTX 4070 Tiの描画・配列化で、シーン構築・保存・表示を含まない。試行順は固定、測定は各1セット。

    scene method spp seconds water_rms blue_rms sky_rms sodium_face_rms white_face_rms
    mixed baseline 4096 32.174 2.78807506e-05 1.04480903e-06 6.02487398e-08 0.0467933322 0.00134861699
    mixed focused 4096 36.606 3.43969909e-05 1.59030423e-06 3.41892399e-07 0.0114016098 0.0138323185
    mixed balanced 4096 36.842 2.60881023e-05 1.07807292e-06 2.03214236e-07 0.0151642885 0.00775838228
    mixed broad 4096 45.509 2.30673143e-05 9.19039431e-07 1.28769153e-07 0.0212330324 0.00420510041
    environment baseline 4096 36.133 1.66998821e-05 3.50443217e-07 3.09251541e-08 8.37347223e-08 1.45866757e-07
    environment focused 4096 41.267 3.22022287e-05 1.09382984e-06 3.30764769e-07 5.1324208e-08 1.00171971e-06
    environment balanced 4096 42.555 2.3730411e-05 6.70918112e-07 1.90672446e-07 4.45336737e-08 4.72893605e-07
    environment broad 4096 36.680 1.92897133e-05 5.21967672e-07 1.06839859e-07 3.25710685e-08 3.73026633e-07

対応パスの領域平均差とその標準誤差。共通seedだが重点抽選は変数を変換する。8パスしかなく、稀な経路による不確かさや多重比較に注意する。

    scene method region paired_mean_difference paired_stderr
    mixed focused water 4.88564631e-07 2.69672859e-07
    mixed focused blue 1.40098539e-07 4.933877e-08
    mixed focused sky -9.32348944e-10 1.44567225e-09
    mixed balanced water 5.29614879e-07 2.38525497e-07
    mixed balanced blue 8.84557229e-08 4.68214283e-08
    mixed balanced sky -4.92584501e-11 1.01410334e-09
    mixed broad water 3.95748175e-07 2.72400056e-07
    mixed broad blue 6.17780791e-08 4.11183021e-08
    mixed broad sky 5.88843827e-11 5.02336401e-10
    environment focused water 1.83697613e-07 1.7933578e-07
    environment focused blue 9.73565565e-08 3.9709132e-08
    environment focused sky -1.38720408e-09 1.25455421e-09
    environment balanced water 3.20180511e-07 1.88112569e-07
    environment balanced blue 5.76619562e-08 2.93444677e-08
    environment balanced sky -6.48866787e-11 8.88891486e-10
    environment broad water 2.06660166e-07 2.57907806e-07
    environment broad blue 4.99840748e-08 2.09474857e-08
    environment broad sky -2.21103457e-10 5.88962397e-10

製品状態4件は同じseed・広帯域寄りβ=0.75・2048 spp×4。上段は適用した別製品の光束比、下段は画素領域の線形輝度。水面の値は光源以外の寄与も含む。

    health led_ratio sox_ratio led_model_lm sox_model_lm
    fresh/new 1.000000000 1.000000000 8575.000000 8575.000000
    clean200a/new 0.804561254 1.000000000 6899.112751 8575.000000
    dirty200a/new 0.691566559 1.000000000 5930.183243 8575.000000
    fresh/nominal5000 1.000000000 0.900000000 8575.000000 7717.500000
    state region paired_mean ratio_to_fresh paired_difference paired_stderr
    clean200a water 3.59096926e-05 0.963127919 -1.37475516e-06 4.76525526e-09
    clean200a blue 3.21368708e-05 0.949730195 -1.70102441e-06 3.31439738e-09
    clean200a sodium_face 1.35699517 0.999999986 -1.93618209e-08 2.0673534e-09
    clean200a white_face 0.870198007 0.804561326 -0.211382699 1.58660779e-05
    dirty200a water 3.51148654e-05 0.941809991 -2.16958234e-06 7.52030815e-09
    dirty200a blue 3.1153408e-05 0.920666248 -2.68448718e-06 5.23076212e-09
    dirty200a sodium_face 1.35699515 0.999999976 -3.29686411e-08 2.59737908e-09
    dirty200a white_face 0.747985168 0.691566671 -0.333595538 2.50387629e-05
    sox5000 water 3.61138187e-05 0.968602752 -1.17062905e-06 4.11130939e-09
    sox5000 blue 3.32163481e-05 0.981631627 -6.21547069e-07 5.47110731e-10
    sox5000 sodium_face 1.22129576 0.900000070 -0.135699424 0.000174697985
    sox5000 white_face 1.0815807 0.999999994 -6.95565261e-09 2.50021027e-09
    health_linear_combination_relative_rms 2.04804776e-07 max_abs 2.25757474e-06

条件ごとの割合と近い時間での別seed比較。後者は31.730秒と28.504秒で完全な同時間ではない。

    metric ratio change_percent
    mixed_broad_water_stderr 0.827356287 -17.264371
    mixed_broad_elapsed 1.414475568 +41.447557
    mixed_focused_sodium_face_stderr 0.243658857 -75.634114
    mixed_focused_white_face_stderr 10.256669337 +925.666934
    environment_focused_sky_stderr 10.695654692 +969.565469
    health_clean200a_water 0.963127919 -3.687208
    health_dirty200a_water 0.941809991 -5.819001
    health_sox5000_water 0.968602752 -3.139725
    timed_method spp seconds water_mean water_stderr_rms water_stderr_p95
    baseline 4096 31.730 3.72328151e-05 2.85192378e-05 5.45535958e-05
    broad 3328 28.504 3.76982821e-05 2.59805494e-05 4.86587556e-05
    timed_broad_water_stderr 0.910983303 -8.901670
    timed_broad_elapsed 0.898331697 -10.166830

OptiX表示の前に負の線形sRGBを輝度保存で非負色域へ写像する。これは表示用の非線形処理であり、不偏性と上の誤差測定に含めない。未処理EXRを別途保存し、往復読み出しのビット一致を確認した。

## 省略の効果

混合光・同4096 sppではbroadの水面標準誤差RMSは通常の0.827356287倍だが、この一回の計測時間は1.414475568倍。別seedで近い描画時間に調整した試行では31.730秒・4096 sppに対し28.504秒・3328 spp、水面誤差比0.910983303。どちらも8パスの一例で時間短縮や品質順位を一般化しない。focusedは混合光のナトリウム灯面で誤差を減らす一方、白色灯面と空では増えた。環境光だけでもfocusedの空は約10.7倍。分散とコストは光源・領域で異なる。

## 限界・次の問い

物理的な同一器具の全方向配光と現地照度の組は[追加探索](../../../research/110-lps-luminaire-data.md)でも未発見。実測画素・照度との精度検証ではない。材質の分光反射率、HDR空、器具の位置と光束は仮定。加齢比は別製品からの移植で、各色や方向で一律に減ることは未検証。重点抽選は固定率で、光源が時変・複数あるとき自動的に最適化されない。白色支配や環境光では悪化する。8群の少数試行、単一GPU・シーン、中心光線マスクの限界があり、高輝度や水面では点状ノイズが残る。

## 失敗の記録

最初の混合光生成では二つの発光体が同じradiance辞書を参照しており、白色LEDへの置き換えでナトリウム側も書き換わった。初期の混合画像と統計は破棄し、片側を独立コピーした後に全方法を再描画した。renderer/mixture110_check.pyでは共有状態が修正前1、修正後0、各初期光束が8575.000000 lmと出力される。環境光だけの画像にはこの不具合はない。

## 再生成

実験108のデータとMitsuba CUDAを準備する。各出力先は未作成にする。下記はPowerShellのコマンド。

    python renderer/outdoor_neon88.py --sodium108 sodium --mix110 mixed --probe110 --spp 1 --output renderer/output110-mask
    foreach ($scene in @('mixed','environment')) {
      foreach ($method in @('baseline','focused','balanced','broad')) {
        $suffix = if ($scene -eq 'mixed') { '-corrected' } else { '' }
        python renderer/outdoor_neon88.py --sodium108 sodium --mix110 $scene --sampling110 $method --spp 512 --batch 32 --passes 8 --seed 13001 --output "renderer/output110-$scene-$method$suffix"
      }
    }
    foreach ($state in @('fresh','clean200a','dirty200a')) {
      python renderer/outdoor_neon88.py --sodium108 sodium --mix110 mixed --sampling110 broad --health110 $state --spp 2048 --batch 32 --passes 4 --seed 14001 --output "renderer/output110-health-$state"
    }
    python renderer/outdoor_neon88.py --sodium108 sodium --mix110 mixed --sampling110 broad --sox110 nominal5000 --spp 2048 --batch 32 --passes 4 --seed 14001 --output renderer/output110-health-sox5000
    python renderer/outdoor_neon88.py --sodium108 sodium --mix110 environment --sampling110 baseline --spp 2048 --batch 32 --passes 4 --seed 14001 --output renderer/output110-environment-final
    python renderer/outdoor_neon88.py --sodium108 sodium --mix110 mixed --sampling110 baseline --spp 512 --batch 32 --passes 8 --seed 15001 --output renderer/output110-mixed-baseline-time
    python renderer/outdoor_neon88.py --sodium108 sodium --mix110 mixed --sampling110 broad --spp 416 --batch 32 --passes 8 --seed 15001 --output renderer/output110-mixed-broad-time
    python renderer/mixture110_check.py
    python renderer/mixture110_health_check.py
    python renderer/mixture110_stats.py
    python renderer/mixture110_health_stats.py
    python renderer/mixture110_timed_stats.py
    python renderer/mixture110_view.py
    python experiments/simulation/110-mixed-wavelength/check.py
