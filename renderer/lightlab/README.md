# 仮想測光実験室

リポジトリ直下で Python と NumPy 2 以降を使用。初回の取得にはネット接続が必要。原データは renderer/local-data に保存する。

```sh
python renderer/fetch_acuvivid.py
python experiments/led/136-virtual-photometry/check.py --measured
python -m renderer.lightlab
```

生成した renderer/output136/index.html をブラウザで開く。数値とグラフは直接光のみ。横方向の曲線は軽量な求積を用いるため、精度の確認には検証スクリプトを使う。

```python
from renderer.lightlab import Lab, direction
from renderer.lightlab.acuvivid import AcuVivid

lamp = AcuVivid()
lab = Lab(lamp, order=2)
print(lab.sphere(.5, 22.5))  # lm
print(lab.scan(direction(45, 90)))
print(Lab(lamp, order=32).lux([0, 0, 1]))  # lx
print(lab.spectrum(direction(0)))
```

Emitter を実装するときは surface(order) で位置[m]と単位法線（各 N×3）、面積重み[m²]（N）を返す。radiance(xyz, omega, nm, state) は位置と出射方向の末尾3成分を除く軸をブロードキャストし、末尾に波長軸を持つ分光放射輝度[W m⁻² sr⁻¹ nm⁻¹]を返す。任意の高速経路 luminance(xyz, omega, state) は同じ分光積分の輝度[cd/m²]を返す。

正面は +Z、C0 は +X 側、角度は度。sphere は全立体角の数値積分。形状は固定で自己遮蔽を扱わない。State の未校正の温度・経年条件をこのLEDに指定するとエラーになる。[実験136の前提・数値・限界](../../experiments/led/136-virtual-photometry/note.md)。
