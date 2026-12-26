# CIE 171 4.1 試験室の CFL 配光を取得・点検

[ベルギーEPBDの照明ソフト認証資料](https://epbd.be/nl/verlichting-erkenningsprocedure/) は CIE 171:2006 の試験ケース4.1/4.4 に対応する4灯の EULUMDAT 配光を電子ファイルとして配布する。試験室用の配光であり、同梱の LDT には `CIE 171`、`Philips 32 Watt PL-T` と光束 2182/2196/2203/2182 lm が記載され、独立した[論文の試験条件](https://www.academia.edu/7757771/Avalia%C3%A7%C3%A3o_do_programa_lightool_segundo_Protocolos_do_Relat%C3%B3rio_T%C3%A9cnico_CIE_171_2006)とも一致する。規格の付録データをEPBDが電子化したもので、計測の生の測定履歴や、今回再計算できない各波長の分光分布ではない。

公開ダウンロードは確認したが、再配布用の明示ライセンスは未確認。原ファイルはコミットせず、URLとZIP・抽出後のSHA-256を固定した取得スクリプトを用いる。既存の異なるファイルは上書きしない。

```powershell
python renderer/office_cie171_photo_fetch.py
python renderer/office_cie171_photo_audit.py
```

4表の相対値は全て同じ。ISYM=0、C=0–330°/30°、γ=0–180°/5°で12×37点。単位は cd/klm で、各灯の光束/1000と変換係数1を掛けて cd を得る。LORを再度掛けない。12C面の方位平均とγ 5°刻み台形による積分値は、2182/2196/2203/2182 lmの入力に対し2172.332007/2186.269976/2193.238960/2172.332007 lm、入力比0.995569206。LDT記載LOR 99.47%、下向き割合55.24%と、数値積分の99.556921%・55.226121%は概ね整合する。分光や角度分布の独立再測定ではない。

γ=0は鉛直下、90°は水平、180°は上。水平γ=90°でも Cによって53.0–120.3 cd/klmであり、下半球だけの面光源や等方点では対応しない。γ=0の各C値は31.7–33.0 cd/klmと一致しないため、数学的な極点値は一意でなく測定・丸め由来の処理が必要。

[ベルギー政府の附属文書 §6.1–6.3](https://leefmilieu.brussels/sites/default/files/user_files/amb20150506_method_peb2014_annex6_nl.pdf#page=18) の図によれば原点は平面図左上、+Xは右、+Yは下、各灯の C0 はすべて +Y、保守率1。灯の位置はそれぞれ (1.695,1.68)、(1.695,5.04)、(5.085,1.68)、(5.085,5.04) m、高さ3.14 m。7×7のセンサー列は+X、行は+Yで、[論文 §3.1.1](https://www.academia.edu/7757771/Avalia%C3%A7%C3%A3o_do_programa_lightool_segundo_Protocolos_do_Relat%C3%B3rio_T%C3%A9cnico_CIE_171_2006) は格子の端距離が格子間隔の半分と明記する。従って x=(j+1/2)6.78/7、y=(i+1/2)6.72/7、i,j=0…6、高さ0.8 m。なおC90が+Xか−Xかを当局文書だけから確定できておらず、両符号の感度比較を行うべき。4灯の総光束と位置対応は番号通りに保つ。

## 49点の測定帯を公式表と照合

[同じEPBDの公式認証ワークブック](https://epbd.be/wp-content/uploads/2020/12/doc_1_3_P_EN_Lighting_software_Recognition_EPB_20110610.zip) の `# 7 Config 1 Values` は49点の測定帯（MB UL/LL）を含む。`python renderer/office_cie171_photo_reference.py` は ZIP の SHA-256 `ea8b8df1df885464f663e25c08e7c14f291b2177b7016688feb4081ac6818a44` を検証して既存データを保護し、内包 XLSM は XML のみ解釈して一切マクロを実行せず、位置・センサー番号と49組の上下限を `experiments/simulation/73-cie171-49/measurement_bands.csv` と突き合わせる。現時点で49組の一致を確認。他者の RADIANCE 計算値は実測帯ではなく、この比較に含めない。
