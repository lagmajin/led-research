# Task 70 の測定配光付き面光源

`office_light.py` は同梱 `2722-001_98W.ldt` の C0/C90 による対称配光から連続方向の放射を求め、Mitsuba の area emitter を方向依存の放射輝度で包む。データ出典は [IEA SHC Task 70 Reference Models, v2](https://zenodo.org/records/20344638)（CC BY 4.0）。光源スペクトルと LDT の同一個体測定は確認していない。LDT は測光分布で、全波長で角度特性が一定と仮定する。

```python
import office_light
# mi.set_variant('cuda_ad_spectral') の後に実行する
mi.set_variant('cuda_ad_spectral')
office_light.register()
# 既存 scene の発光面: radiance は既存蛍光灯スペクトル
scene['emitter']['emitter'] = {
    'type': 'office_measured_area',
    'nested_emitter': {'type': 'area', 'radiance': spectrum},
}
s = mi.load_dict(scene)
office_light.prepare_scene(s)
image = mi.render(s, spp=...)
```

データのガンマは0–90°、0.5°刻み、2つの C 平面、C0・C90。ISYM=4の反射対称を使い、C平面間は角度に対し線形補間する。C0をワールドX軸、C90をY軸に配置するが、設置器具の配向との対応は確認できていない。測定光度 $I(\gamma,\phi)$ の法線比を $g$ とし、CAD 面の各点から一様の $L=L_0g/\cos\gamma$ を発光させる。面全体を遠方から見た光度は $A L\cos\gamma=A L_0g$ となり、測定配光比に一致する。これは発光面の空間変化を一様とする近似で、測定配光は近接場の放射輝度を一意に決めない。データは75°以降でゼロ、背面光はゼロ。微小な余弦のときゼロとして分母の破綻を防ぐ。

法線輝度は従来の Lambert と揃え、積分光束は調整していない。全下半球の数値積分ではこの測定配光の光束は同一法線輝度の Lambert の 0.5658773635 倍。LDT の candela や光源の公称ルーメンへは絶対校正していない。Mitsuba 標準 area の光源面サンプリング密度を変更せず、sample_direction と光源可視で同じ方向係数を乗じる。方角に合った重要度サンプリングではないので、ノイズやコストを別途測る必要がある。

`python renderer/office_light_check.py` は CUDA spectral で簡易シーンを描き、CPUの独立補間とGPUを259方向で比較（最大絶対差 2.13e-7）。面が2 m×2 m、受光点はその中心の1 m下、無遮蔽・単位法線放射輝度の直射照度を、1000×1000中点則 1.579749718 と200000標本の sample_direction 1.5775136、標準誤差 0.0024189 で比較する（seed 7001）。これは実測器具の近接輝度測定との比較ではない。カスタム emitter と nested area の参照保持について [Mitsuba issue #771](https://github.com/mitsuba-renderer/mitsuba3/issues/771) を参照。
