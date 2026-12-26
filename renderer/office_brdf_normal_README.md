# 実測 BRDF の法線方向で結果が揺れた原因

## 再現と原因

Mitsuba 3.10.0 の [measured.cpp](https://github.com/mitsuba-renderer/mitsuba3/blob/v3.10.0/src/bsdfs/measured.cpp#L150-L156) は、等方試料 `m_isotropic` の場合、クラスの `int m_reduction;` を初期化しないまま、`sample`・`eval`・`pdf` の分岐 `if (m_reduction >= 2)` で参照している。非等方試料ではコンストラクタ内で初期化される。今回の RGL `colodur_kalahari_2a` は等方試料である。これは未初期化メンバの使用であり、乱数標本ノイズとは別の実装問題。

RAW 測定角度・測定値・波長と入力方向の SHA-256 はプロセス間で一致し、`dr.eval()`、`dr.sync_thread()`、NumPy へのコピーを行っても、標準プラグインの出力が2通りになった。CUDAだけでなくLLVMでも再現。入射0°の400構成のうち384構成で、標準版のプロセス間差は最大0.007501617 sr⁻¹（比較量は f_r cosθo）。入射が0°でなく出射だけ0°の構成ではこの大きな差は出なかった。

元ソースの `int m_reduction;` だけを `int m_reduction = 1;` に変更し、別名 `measured_fixed.dll` を隔離ディレクトリへ構築した。設定値1なら等方試料では対称性還元分岐を通らず、非等方試料は元どおりコンストラクタ内で上書きする。ユーザーのインストール済み Mitsuba や既存プラグインは変更しない。

| 環境・測定点 | 標準版の独立8プロセス | 修正版の独立8プロセス |
|---|---|---|
| CUDA、2952構成の相対RMSE | 0.011700948374 / 0.012117547545 の2値 | 0.011700948374 の1値 |
| CUDA、法線入射のプロセス間最大差 | 0.007501617074 sr⁻¹ | 0 |
| LLVM、2952構成の相対RMSE | 0.011701006012 / 0.012117603465 の2値 | 0.011701006012 の1値 |
| LLVM、法線入射のプロセス間最大差 | 0.007501617074 sr⁻¹ | 0 |

修正版はCUDA・LLVMそれぞれ8プロセス間で全評価点がビット一致した。これは同一試料・特定環境での実験で、全OS・全試料や全角度での安定性を保証しない。

## 実測点との残差は別問題

RGL の RAW と比較した4波長・2952構成は、処理済みBRDFを作るのに使った測定データであり、独立した未使用データではない。修正後も、入射・出射とも法線の1構成に最大差0.303522091925 sr⁻¹が残る。測定側の値は749.712 nmで約0.000779468、修正済みモデルは約0.30430156（両者とも f_r cosθo）。この原因が測定装置の遮蔽か欠測処理かは未確認。未初期化の修正だけでRAWの外れ値や未測定角度の精度が解決したと見なしてはならない。

## 隔離ビルドと再現

Windows、Visual Studio 2022 Community C++ ツール、Python、NumPy、Git、インターネット、`%TEMP%/mitsuba-rgltest` の Mitsuba 3.10.0 wheel が必要。`--wheel-root` と `--vcvars` は別の場所を指定できる。ビルドスクリプトは公式 v3.10.0 ソースのSHA-256、struct-jit のコミットを固定し、nanobind/pefile を出力先だけにインストールする。生成物は `%TEMP%/office_brdf_normal_repro` 以下に置き、生成DLL・依存ライブラリや RAW をリポジトリにコミットしない。

```powershell
python renderer/office_brdf_normal_build.py
python renderer/office_brdf_normal_compare.py --plugin measured --variant cuda_ad_spectral
python renderer/office_brdf_normal_compare.py --plugin measured_fixed --variant cuda_ad_spectral
python renderer/office_brdf_normal_compare.py --plugin measured_fixed --variant llvm_ad_spectral
```

照合用のRAWとBSDFは `office_brdf_raw_check.py` が示すSHA-256のファイルを `%TEMP%` に置く。RAWは [RGLの配布](https://d38rqfq1h7iukm.cloudfront.net/media/materials/colodur_kalahari_2a/colodur_kalahari_2a.pickle)。ハッシュ確認と制限付きUnpicklerを用い、任意のpickleは開かない。

別シーンへの組み込み例は `mi.file_resolver().prepend(str(plugin_root))` とし、材質 type を `measured_fixed` に変える。プラグインの隔離ビルドの検証であり、既存画像がすべて修正版で再描画されたことを意味しない。描画器での画素差・性能・他材質への影響は別途評価が必要。
