# 同一器具の近接測定・照度・実写: 公開データ探索

2026-12-26時点の調査。要求は同じ物理器具について、近接の位置・方向の発光、形状、独立した照度計測、同条件の校正実写が揃うこと。以下は一部が揃う候補であり、完全な一致の主張ではない。

## OSRAM GW CSSRM3.PM

[メーカーのダウンロード一覧](https://www.osram.com/apps/downloadcenter/os/?path=%2Fos-files%2FOptical+Simulation%2FLED%2FOSLON%2FOSLON+Square%2FOSLON+Square%2FGW+CSSRM3.PM%2F) には同型番・同日付20231016のTTR（約1.2 GB）、IESTM25（約1.1 GB）、ASCIIレイ、IES、EULUMDAT、CADがある。[メーカー技術資料AN086](https://look.ams-osram.com/m/f66d917c5267092/original/Importing-rayfiles-and-ray-measurement-files-of-LEDs.pdf)はTTRの角度ごとの測定画像・位置・方向を説明する。同型番・日付が一致することは、同一の物理個体や測定回である証明ではない。測定値を試料間の代表値や全個体の保証値としない。

ダウンロード／使用にメーカーの免責・使用条件への同意が必要とページに明記されているため、内容を未取得。光源単体の近接データ候補で、部屋の形状・独立した照度計・同条件の校正実写は一覧では確認できない。ファイル中身を検査するまでは、レイデータとIES/CADの単位、測定個体、姿勢、校正を同一とみなさない。

## その他の候補

[near_ps](https://github.com/yqueau/near_ps) は近距離LED光源の較正パラメータと複数画像、物体形状を公開する。光源は較正した点モデルで、LEDの発光面における位置×方向の近接輝度と独立照度測定は未確認。画像・3Dデータの再利用ライセンスも別途確認が必要。物体の相対レンダリング比較には候補だが、室全体と光源の近接配光の独立検証ではない。

[OpenSubstance](https://opensubstance.github.io/) は多照明のHDR画像・カメラ・一部の3D形状を記載するが、配布ページでは申請手順があり、照度計と同一光源の位置×方向の実測は未確認。前回の[Normbox](https://doi.org/10.1111/cgf.13470) は面内分光輝度と参照試料の有力な候補だが、配布ZIPの取得がタイムアウトした。実測同一性・単位を確認できないデータを結果として使わない。
