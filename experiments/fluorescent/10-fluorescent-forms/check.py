# ============================================================
# 10-fluorescent-forms: 蛍光灯の形態 (直管・丸形・コンパクト)
#
#   問い 1: 管を曲げても (直管 → 丸形) Φ = π A L は同じ形で使えるか。
#           丸形 (円環) の面積は Pappus の定理で π D_mean × π d になるか
#   問い 2: 直管 T8・丸形 30 形・コンパクト (電球型) を同じ Φ = π A L で比べると、
#           平均面輝度 L と効率 (lm/W) はどう違うか
#   問い 3: コンパクト形は同じ 810 lm でも外径 (D 50-90 mm) で L がどう変わるか。
#           電球型 LED (同じ 810 lm、外径 60 mm) と比べる
#
#   前提:
#   - Φ = π A L は凸 (自己遮蔽のない) ランバート面で厳密 (06 の証明)。
#     円環 (トーラス) の表面積は Pappus の定理: A = (2π R_mean)(2π r) = (π D_mean)(π d)。
#   - 丸形蛍光灯 30 形: ホタルクス FCL30EX-D/28-XL2 (28 W、2050 lm、73.2 lm/W、
#     外径 225 mm、管径 29 mm、内径 167 mm)。旧型 FCL30EX-D/28-X (28 W、2160 lm、
#     6000 h) も比べる。出典: ホタルクス / NEC カタログ。
#   - 直管 T8: 06 と同じ 26 mm × 1.16 m、定格 3350 lm (36 W)。
#   - 電球形蛍光灯 (60 形、12 W、810 lm、67.5 lm/W):
#       D 形 パナソニック EFD15EL12E (外径 50 mm、長さ 108 mm)
#       スパイラル G15 形 パナソニック EFG15EL/12 (外径 90 mm、長さ 130 mm)
#       A 形 EFA12EL (外径 60 mm、全長 123 mm)
#     発光面積は「外径 D の球の表面積 π D²」とみなす (下限側の平均。実際は発光管や
#     グローブの形で面積が決まる)。電球型 LED は YAZAWA LDA7LG2 (7.2 W、810 lm、
#     外径 60 mm、全長 108 mm、Ra80、2700 K) を比較に使う。
#   - 「平均面輝度」L = Φ/(π A) は発光面積における平均。口金側の暗部・管の端は入れない。
# ============================================================
import numpy as np

print("### 1. 丸形 (円環) の面積 — Pappus の定理")
print()
D_out, d_round, D_in = 225.0, 29.0, 167.0  # mm (FCL30EX-D 30 形)
D_mean_a = 0.5 * (D_out + D_in)
D_mean_b = D_out - d_round
R_mean, r_tube = 0.5 * D_mean_a * 1e-3, 0.5 * d_round * 1e-3
L_tube = 2 * np.pi * R_mean
A_torus = (2 * np.pi * R_mean) * (2 * np.pi * r_tube)
A_pappus = np.pi * (D_mean_a * 1e-3) * (np.pi * d_round * 1e-3)
print("| 量 | 値 |")
print("|---|---|")
print(f"| 外径 / 管径 / 内径 [mm] | {D_out:.0f} / {d_round:.0f} / {D_in:.0f} |")
print(f"| 平均径 D_mean = (外径 + 内径)/2、外径 − 管径 [mm] | {D_mean_a:.1f}、{D_mean_b:.1f} |")
print(f"| 管の長さ (平均径の円周) [m] | {L_tube:.4f} |")
print(f"| 面積 A = π D_mean × π d = 4π² R r [m²] | {A_torus:.5f} ({A_pappus:.5f}) |")
print()
assert abs(D_mean_a - D_mean_b) < 1e-12
assert abs(A_torus - A_pappus) < 1e-15
print(f"平均径は 2 通りで一致 ({D_mean_a:.1f} mm)。面積は {A_torus:.5f} m²。直管と同じく")
print("Φ = π A L がそのまま使える (曲げは面積の形を変えるだけ; 分類 A)。")
print()

# ---------------- 2. 直管・丸形・コンパクトの比較 ----------------
d8, L8 = 0.026, 1.16
A8 = np.pi * d8 * L8
PHI8 = 3350.0
L8_rated = PHI8 / (np.pi * A8)
L8_06 = 11000.0
PHI8_06 = np.pi * A8 * L8_06
A_D50 = np.pi * 0.050**2
A_D60 = np.pi * 0.060**2
A_D90 = np.pi * 0.090**2

forms = [
    ("直管 T8 36 W", "26 mm × 1.16 m", A8, PHI8, 36.0),
    ("丸形 30 形 (FCL30EX-D 28 W)", "外径 225 / 管径 29 mm", A_torus, 2050.0, 28.0),
    ("丸形 30 形 (旧型 FCL30EX-D/28-X)", "外径 225 / 管径 29 mm", A_torus, 2160.0, 28.0),
    ("コンパクト D 形 12 W (EFD15EL12E)", "球 D 50 mm (下限)", A_D50, 810.0, 12.0),
    ("コンパクト A 形 12 W (EFA12EL)", "球 D 60 mm (下限)", A_D60, 810.0, 12.0),
    ("コンパクト G15 形 12 W (EFG15EL/12)", "球 D 90 mm (下限)", A_D90, 810.0, 12.0),
]

print("### 2. 形態ごとの面積・全光束・平均面輝度・効率")
print()
print("| 形態 | 寸法 | 発光面積 A [m²] | 定格光束 Φ [lm] | L = Φ/(πA) [cd/m²] | 効率 [lm/W] |")
print("|---|---|---|---|---|---|")
L_map = {}
for name, dims, A, phi, W in forms:
    L = phi / (np.pi * A)
    L_map[name] = L
    print(f"| {name} | {dims} | {A:.5f} | {phi:.0f} | {L:.0f} | {phi / W:.1f} |")
print()
print(f"直管 T8 の定格 3350 lm から L = {L8_rated:.0f} cd/m² (06 の入力 11,000 は "
      f"{L8_06 / L8_rated - 1:+.1%})。06 の L = 11,000 から出した全光束は {PHI8_06:.1f} lm。")
print(f"丸形 30 形 (28 W、2050 lm) は直管 T8 より平均面輝度が "
      f"{L_map['丸形 30 形 (FCL30EX-D 28 W)'] / L8_rated - 1:+.1%} 高い。")
print(f"同じ 810 lm のコンパクト形でも、D 50 mm の D 形は {L_map['コンパクト D 形 12 W (EFD15EL12E)']:.0f}、")
print(f"D 90 mm の G15 形は {L_map['コンパクト G15 形 12 W (EFG15EL/12)']:.0f} cd/m² で、"
      f"面積比 (90/50)² = {(90/50)**2:.2f} 倍の差。")
print()
assert abs(L_map["丸形 30 形 (FCL30EX-D 28 W)"] - L_map["丸形 30 形 (旧型 FCL30EX-D/28-X)"]) > 100
assert L_map["コンパクト D 形 12 W (EFD15EL12E)"] > L_map["コンパクト A 形 12 W (EFA12EL)"] > L_map["コンパクト G15 形 12 W (EFG15EL/12)"]

# ---------------- 3. 電球型 LED (同じ 810 lm) との比較 ----------------
PHI_LED, W_LED = 810.0, 7.2
A_LED = np.pi * 0.060**2
L_LED = PHI_LED / (np.pi * A_LED)
ratio = L_map["コンパクト D 形 12 W (EFD15EL12E)"] / L_LED
print("### 3. 電球型 LED (60 形、810 lm、外径 60 mm) との比較")
print()
print("| ランプ | 消費電力 [W] | 効率 [lm/W] | 面積の仮定 | A [m²] | L [cd/m²] |")
print("|---|---|---|---|---|---|")
print(f"| 電球型蛍光灯 D 形 12 W | 12 | {810.0 / 12:.1f} | 球 D 50 mm | {A_D50:.5f} | {L_map['コンパクト D 形 12 W (EFD15EL12E)']:.0f} |")
print(f"| 電球型 LED 60 形 7.2 W | 7.2 | {PHI_LED / W_LED:.1f} | 球 D 60 mm | {A_LED:.5f} | {L_LED:.0f} |")
print()
print(f"D 50 mm の D 形は、同じ 810 lm の電球型 LED (D 60 mm) より面積が小さく "
      f"(50/60)² = {(50 / 60)**2:.3f} 倍、平均面輝度は {ratio:.2f} 倍 ({L_LED:.0f} → "
      f"{L_map['コンパクト D 形 12 W (EFD15EL12E)']:.0f} cd/m²)。効率は LED が "
      f"{(PHI_LED / W_LED) / (810.0 / 12.0):.2f} 倍。")
print()
assert abs(L_map["コンパクト D 形 12 W (EFD15EL12E)"] / L_LED - (60.0 / 50.0) ** 2) < 1e-9
assert ratio > 1.4

# ---------------- 4. 恒等の数値確認 ----------------
print("### 4. Φ = π A L の逆算 (各形態)")
print()
max_rel = 0.0
for name, dims, A, phi, W in forms:
    L = phi / (np.pi * A)
    rel = abs(np.pi * A * L - phi) / phi
    max_rel = max(max_rel, rel)
    print(f"| {name} | π A L = {np.pi * A * L:.6f} lm | 相対差 {rel:.2e} |")
print()
print(f"最大の相対差 {max_rel:.2e} (浮動小数の丸めのみ)。")
assert max_rel < 1e-12
print("assert: すべて通過")
