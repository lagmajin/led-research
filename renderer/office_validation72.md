# 実測照度と実測BRDFの条件付き比較

## 照度: 実測試験室と近似モデル

[CIE 171 4.1 の公開検証資料](https://content.gitbook.com/content/fKJnzF2TwHA3APPbiCpF/blobs/bxotm0zgXgVtLVOBOx7w/CIE171_Testing.pdf) pp.4–5 および pp.75–76 の5点（四隅と中央）の測定帯を使用した。資料は6.78×6.72×3.24 mの試験室、天井・壁・床反射率 0.70 / 0.41 / 0.06、4つの蛍光灯の測定光束 2182 / 2196 / 2203 / 2182 lm、7×7点で床上0.8 mの照度を記載している。

元の器具配光ファイルは未入手。各ランプは等方点、センサーは図を7×7のセル中心と解釈し、室は完全拡散・閉室として描画した。実験室は Task70 のオフィスとは別で、実写・天空画像は対応していない。測定帯の中点は丸められた上下限から計算した参考値で、元の生測定値ではない。点の値が帯に入っても CIE の合格試験とはいえない。

```powershell
python renderer/office_cie171_approx.py --samples 1048576 --seed 72021 --output renderer/output-cie171-approx-1m
python renderer/office_cie171_approx.py --samples 1048576 --seed 72022 --output renderer/output-cie171-approx-1m-seed2
python experiments/simulation/72-measured-illuminance/check.py
```

seed 72021 では5点の測定帯中点の平均85.000000 lxに対し、モデル平均76.280708 lx、RMSE 9.338650 lx、平均偏差−10.257990%。中央は測定帯105–137 lxに対し105.628804 lx（MC標準誤差0.361419 lx）。5点の点推定値は帯内だが、中央は下端に近く、2回目のseed 72022では106.071743 lx。モデルの配光と測定位置の不確かさはMC標準誤差に含まれない。

## BRDF: 初期化と測定点への再現

[Mitsuba 3.10.0 の `measured.cpp`](https://github.com/mitsuba-renderer/mitsuba3/blob/v3.10.0/src/bsdfs/measured.cpp) では等方試料について `m_reduction` が未初期化で読まれる。隔離ビルドはこのメンバを1に初期化し、別名 `measured_fixed` として読み込む。CUDAとLLVMのそれぞれ8つの別プロセスで標準版は出力が2種類、修正版は各8回が一致。Windows・Mitsuba 3.10.0での再現手順は [office_brdf_normal_README.md](office_brdf_normal_README.md)。既存の Mitsuba インストールは変更しない。

修正版を用い、実測RAWの32構成×4波長（入射・出射10〜70°）で、平行光が測定BRDF面へ当たる場面をレンダリングして RAW の `f_r cosθ` と比較した。相対RMSE 0.000000704891、最大差 0.000000844 sr⁻¹。ただし同じRAWが加工済みBRDFの構成に使われたので、未使用データの検証ではない。法線入射・法線出射の別点では修正後も0.303522 sr⁻¹の差があり、その原因も未確定。

```powershell
python renderer/office_brdf_normal_build.py
python renderer/office_brdf_normal_repeat.py --runs 8 --variant cuda_ad_spectral
python renderer/office_brdf_normal_repeat.py --runs 8 --variant llvm_ad_spectral
python renderer/office_direct_measured.py --plugin measured_fixed
```

RAW と BSDF の取得先・ハッシュは [office_v3_README.md](office_v3_README.md) と `office_brdf_raw_check.py`。入力pickleはハッシュを確認した同一データのみ制限付きで開く。

## 修正を適用したフルHD画像

下記は Task70 オフィスに RGL の**別試料**の壁材を置いた別シーンで、上記 CIE 実験室の測定値とは比較できない。窓・天空・光源の近似は [office_v3_README.md](office_v3_README.md)。

```powershell
foreach ($seed in 220..227) {
  python renderer/office_v4.py --fixed-plugin-root "$env:TEMP\office_brdf_normal_repro" --width 1920 --height 1080 --spp 2048 --depth 24 --seed $seed --output "renderer/output-office-fixed-seed$seed"
}
$passes = foreach ($seed in 220..227) { "renderer/output-office-fixed-seed$seed/room_linear.npy" }
python renderer/office_converge.py @passes --output renderer/output-office-fixed-16384 --exposure 35
python renderer/view_display.py --input renderer/output-office-fixed-16384/room_linear.npy --output renderer/output-office-fixed-16384/display --exposure 35
```

同じ8種のseedの標準プラグイン画像と修正版画像を各々平均すると、対象画素の線形輝度差RMSEは平均輝度の0.000687805%。この1場面での比較であり、他の材質・場面にも影響がないという証拠ではない。修正版の独立8192 spp×2群の輝度差RMSEは平均の1.511050%で、合成画像の真値との差そのものではない。

対応する実写・天空・照度・再描画可能な幾何が一式揃うデータの探索は [office_study_data.md](office_study_data.md) を参照。
