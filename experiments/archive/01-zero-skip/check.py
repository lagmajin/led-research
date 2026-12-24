import numpy as np

np.random.seed(0)

# ============================================================
# 問い: ゼロ寄与項のスキップ (分類 A 恒等)
#   行列ベクトル積 y = A x において、A[i,j] == 0 の項を
#   スキップしても結果はビット一致するか？
#
# 重要: BLAS (A @ x) は加算順序/FMA が実装依存なので、
#       「ゼロ項を含む左→右加算」と「ゼロ項をスキップした左→右加算」
#       を同一順序で比較し、スキップそのものの影響を分離する。
# ============================================================

n = 64
m = 48

# 行列 A: いくつかの要素を厳密に 0 にする
A = np.random.randn(n, m).astype(np.float64)
zero_mask = np.random.rand(n, m) < 0.3
A[zero_mask] = 0.0

# ベクトル x: 有限の値 (0 * Inf や 0 * NaN を避ける)
x = np.random.randn(m).astype(np.float64)

# 1) ゼロ項を含めて左から右へ加算 (リファレンス)
y_ref = np.zeros(n, dtype=np.float64)
for i in range(n):
    for j in range(m):
        y_ref[i] += A[i, j] * x[j]   # A[i,j]==0 の項も 0.0 を加算

# 2) ゼロ項をスキップして左から右へ加算
y_skip = np.zeros(n, dtype=np.float64)
for i in range(n):
    for j in range(m):
        if A[i, j] == 0.0:
            continue
        y_skip[i] += A[i, j] * x[j]

# 3) BLAS による計算 (比較用: 加算順序が異なるため一致しない可能性あり)
y_blas = A @ x

# 検証
ref_vs_skip = np.array_equal(y_ref, y_skip)
ref_vs_blas = np.array_equal(y_ref, y_blas)
max_abs_diff_ref_skip = float(np.max(np.abs(y_ref - y_skip)))
max_abs_diff_ref_blas = float(np.max(np.abs(y_ref - y_blas)))

print("| 項目 | 値 |")
print("|---|---|")
print("| 行列サイズ (n x m) | {} x {} |".format(n, m))
print("| ゼロ要素の割合 | {:.1%} |".format(float(np.mean(zero_mask))))
print("| 省いた乗算加算回数 | {} |".format(int(np.sum(zero_mask))))
print("| y_ref == y_skip (ビット一致, 左→右加算) | {} |".format(ref_vs_skip))
print("| y_ref == y_blas (ビット一致, BLAS) | {} |".format(ref_vs_blas))
print("| 最大絶対誤差 ref vs skip | {:.3e} |".format(max_abs_diff_ref_skip))
print("| 最大絶対誤差 ref vs blas | {:.3e} |".format(max_abs_diff_ref_blas))

assert ref_vs_skip, "ゼロ寄与項をスキップしても左→右加算ならビット一致しなければならない"
assert max_abs_diff_ref_skip == 0.0, "最大絶対誤差は 0 でなければならない"

print("\n結論: ゼロ係数項をスキップしても (同一加算順序なら) 行列ベクトル積は")
print("      ビット一致し、演算回数を {:.1%} 削減できる (分類 A 恒等).".format(
    float(np.mean(zero_mask))))
print("注意: BLAS (A @ x) とは加算順序/FMA の違いでビット不一致になりうる。")
print("      スキップ最適化は実装の加算順序を揃える必要がある (罠).")
