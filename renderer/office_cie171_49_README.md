# CIE 171 4.1: 実測配光を使った49点照度

[EPBD公式ページ](https://epbd.be/nl/verlichting-erkenningsprocedure/)はCIE 171の4灯の測定配光を電子化したEULUMDATとして配布する。原ファイルは明示的な再配布ライセンスを確認できなかったため `local-data/cie171/` に置き、リポジトリに含めない。取得スクリプトは公式URLとSHA-256を固定し、既存の異なるファイルを上書きしない。公式XLSMはデータをZIP/XMLとして読み、マクロを実行しない。

```powershell
python renderer/office_cie171_photo_fetch.py
python renderer/office_cie171_photo_audit.py
python renderer/office_cie171_photo_reference.py
python renderer/office_cie171_profile_check.py
```

[当局の座標資料](https://leefmilieu.brussels/sites/default/files/user_files/amb20150506_method_peb2014_annex6_nl.pdf#page=18)の灯配置とC0=+Y、公開論文の端半間隔の7×7格子を使う。C90の符号は原資料だけでは確定できないため、既定の−Xと逆向き+Xを両方計算する。下半球だけでなく上半球の配光も用い、LDTの光束にすでに含まれる器具効率を重ね掛けしない。面は拡散、灯具は配光を持つ点光源、扉の細部を省く。

```powershell
$labels = @('', '-seed2', '-seed3', '-seed4')
for ($i = 0; $i -lt 4; $i++) {
  $seed = 73010 + $i; $suffix = $labels[$i]
  python renderer/office_cie171_49.py --samples 1048576 --seed $seed --mode measured --azimuth-sign -1 --output "renderer/output-cie171-49-measured-1m$suffix"
  python renderer/office_cie171_49.py --samples 1048576 --seed $seed --mode measured --azimuth-sign 1 --output "renderer/output-cie171-49-measured-reverse-1m$suffix"
  python renderer/office_cie171_49.py --samples 1048576 --seed $seed --mode isotropic --output "renderer/output-cie171-49-isotropic-1m$suffix"
}
python renderer/office_cie171_49_check.py
python renderer/office_cie171_49_analysis.py --save experiments/simulation/73-cie171-49/results.csv
python experiments/simulation/73-cie171-49/check.py
python renderer/office_cie171_49_view.py
```

画像化には Pillow が必要。`measurement_bands.csv` の49組の帯はEPBDワークブックと照合済み、`published_radiance_lx` は[別報告](https://content.gitbook.com/content/fKJnzF2TwHA3APPbiCpF/blobs/bxotm0zgXgVtLVOBOx7w/CIE171_Testing.pdf)の他ソフトの値であり、測定値ではない。表示する基準値は丸め済み測定帯の中点で、生の測定値でも面積平均でもない。測定帯に入っても、C90、点光源、材質の角度依存、近接場、ドアなどの不確かさがあり、CIE認証の合否には使えない。

BRDF法線残差の遮蔽域検査は [office_brdf_residual_README.md](office_brdf_residual_README.md)。同時刻の実写・照度・天空と3D入力が揃う別の公開データは[探索メモ](office_study_data.md)。
