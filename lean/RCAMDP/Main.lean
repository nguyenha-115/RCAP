import RCAMDP.Prop17

/-!
# Các định lý chính, phát biểu gọn theo từng mục của báo cáo

Tệp này chỉ gom lại những gì đã chứng minh ở các tệp trước. Để biết các định lý nói gì, đọc
`RCAMDP/Defs.lean` rồi đọc tệp này là đủ.
-/

set_option linter.unusedSectionVars false

open Filter Topology

namespace RCAMDP

variable {S A : Type*} [Fintype S] [Fintype A] [Nonempty S] [Nonempty A]

/-- **Bổ đề 1** (mục 6.1). Với mọi mô hình `P`, mọi `σ ∈ (0,1]`, mọi chính sách dừng `π` (có thể ngẫu
nhiên) và phần thưởng `c` nằm trong `[0,1]`:

(a) `sp(𝓛 h - 𝓛 h') ≤ (1-σ) sp(h - h')`;

(b) phương trình `g + h = 𝓛 h` có nghiệm, `g` duy nhất, `h` duy nhất sai khác một hằng số,
`sp(h) ≤ 1/σ`, `(1/n) 𝓛ⁿ v → g` với mọi `v`, và `J_c(π; s) = g` với mọi trạng thái đầu `s`. -/
theorem bo_de_1 {P : S → A → S → ℝ} (hP : IsKernel P) {σ : ℝ} (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    {π : S → A → ℝ} (hπ : IsStationary π) {c : S → A → ℝ} (hc : ∀ s a, 0 ≤ c s a ∧ c s a ≤ 1) :
    (∀ h h' : S → ℝ,
      sp (fun s => LPi P σ c π h s - LPi P σ c π h' s) ≤ (1 - σ) * sp (fun s => h s - h' s)) ∧
    ∃ (g : ℝ) (h : S → ℝ), (∀ s, g + h s = LPi P σ c π h s) ∧
      (∀ (g' : ℝ) (h' : S → ℝ), (∀ s, g' + h' s = LPi P σ c π h' s) →
        g' = g ∧ ∃ k, ∀ s, h' s = h s + k) ∧
      sp h ≤ 1 / σ ∧
      (∀ (v : S → ℝ) (s : S),
        Tendsto (fun n : ℕ => (1 / (n : ℝ)) * (LPi P σ c π)^[n] v s) atTop (𝓝 g)) ∧
      ∀ s, Jat P σ c (stat π) s = g := by
  refine ⟨lemma1a hP hσ0 hσ1 hπ c, ?_⟩
  obtain ⟨h, hs⟩ := gainPi_spec hP hσ0 hσ1 hπ c
  exact ⟨gainPi P σ c π, h, hs, fun g' h' hs' => lemma1b_unique hP hσ0 hσ1 hπ hs' hs,
    lemma1b_span_one hP hσ0 hσ1 hπ hc hs, lemma1b_iterate hP hσ0 hσ1 hπ c,
    lemma1b_value hP hσ0 hσ1 hπ c⟩

/-- **Bổ đề 1 cho toán tử tối ưu, và (A.6a)** (đầu Phụ lục A.6). Với mọi phần thưởng `c` (dấu và độ
lớn tùy ý): toán tử tối ưu co với hệ số `1-σ`; phương trình Bellman tối ưu có nghiệm, `g` duy nhất và
đúng là gain bền vững lớn nhất trong mọi chính sách, kể cả có nhớ; `sp(h) ≤ rng(c)/σ`. -/
theorem bo_de_1_toi_uu {P : S → A → S → ℝ} (hP : IsKernel P) {σ : ℝ} (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (c : S → A → ℝ) :
    (∀ h h' : S → ℝ,
      sp (fun s => LOpt P σ c h s - LOpt P σ c h' s) ≤ (1 - σ) * sp (fun s => h s - h' s)) ∧
    (∃ h : S → ℝ, (∀ s, gstar P σ c + h s = ⨆ a, (c s a + worst σ (P s a) h)) ∧
      sp h ≤ rng c / σ) ∧
    (∀ (g' : ℝ) (h' : S → ℝ), (∀ s, g' + h' s = ⨆ a, (c s a + worst σ (P s a) h')) →
      g' = gstar P σ c) ∧
    IsGreatest {x | ∃ π : Policy S A, IsPolicy π ∧ x = J P σ c π} (gstar P σ c) := by
  obtain ⟨h, hs⟩ := gstar_spec hP hσ0 hσ1 c
  exact ⟨lemma1a_opt hP hσ0 hσ1 c, ⟨h, hs, lemma1b_opt_span hP hσ0 hσ1 hs⟩,
    fun g' h' hs' => (gstar_eq hP hσ0 hσ1 hs').symm, gstar_isGreatest hP hσ0 hσ1 c⟩

/-- **Định lý 10(a), chiều "không ai vượt được"** (mục 6.7, A.6(a)). Với mọi chính sách, kể cả có nhớ
và ngẫu nhiên, và mọi `λ ≥ 0`: `J_r(π) + λ J_u(π) ≤ g⋆_{r+λu}`; nên nếu `J_u(π) ≥ τ` thì
`J_r(π) ≤ g⋆_{r+λu} - λτ`. Không cần giả thiết khả thi, cũng không cần `r, u ∈ [0,1]`. -/
theorem dinh_ly_10a_can_tren {P : S → A → S → ℝ} (hP : IsKernel P) {σ : ℝ} (hσ0 : 0 < σ)
    (hσ1 : σ ≤ 1) (r u : S → A → ℝ) {π : Policy S A} (hπ : IsPolicy π) {l : ℝ} (hl : 0 ≤ l) :
    J P σ r π + l * J P σ u π ≤ gstar P σ (fun s a => r s a + l * u s a) ∧
    ∀ τ, τ ≤ J P σ u π → J P σ r π ≤ gstar P σ (fun s a => r s a + l * u s a) - l * τ := by
  have h1 := theorem10a hP hσ0 hσ1 r u hπ hl
  refine ⟨h1, fun τ hτ => ?_⟩
  have h2 := mul_le_mul_of_nonneg_left hτ hl
  linarith

/-- **Định lý 10** (mục 6.7), trừ hai ý: phần "tính được trong thời gian đa thức" ở (a) và câu "trên
hầu như mọi lần chạy" ở (c).

Giả thiết: `P` là mô hình hợp lệ, `σ ∈ (0,1]`, `r, u ∈ [0,1]`, và có chính sách dừng đạt
`g_u^π ≥ τ`. Kết luận:

(a) `ρ⋆ = inf_{λ≥0} {g⋆_{r+λu} - λτ}` là cận trên đúng của `J_r(π)` trên mọi chính sách (kể cả có
nhớ) thỏa `J_u(π) ≥ τ`, tức là `OPT_{Π_H}(τ) = ρ⋆`;

(b) với mọi `V > 0`, chính sách nợ an toàn tồn tại, và mọi chính sách như vậy đạt `J_u ≥ τ` và
`J_r ≥ OPT_{Π_H}(τ) - (1/V)(½ + 1/σ)`;

(c) sau `n` bước, trước mọi đối thủ có nhớ và từ mọi trạng thái đầu, trung bình kỳ vọng của `u` hụt
so với `τ` không quá `4 √((V + 1/σ)/n)`. -/
theorem dinh_ly_10 {P : S → A → S → ℝ} (hP : IsKernel P) {σ : ℝ} (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    {r u : S → A → ℝ} (hr : ∀ s a, 0 ≤ r s a ∧ r s a ≤ 1) (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1)
    {τ : ℝ} (hkhathi : ∃ w : S → A → ℝ, IsStationary w ∧ τ ≤ gainPi P σ u w) :
    (IsLUB {x | ∃ π : Policy S A, IsPolicy π ∧ τ ≤ J P σ u π ∧ x = J P σ r π}
        (rhoStar P σ r u τ) ∧
      OPT P σ r u τ = rhoStar P σ r u τ) ∧
    ∀ V : ℝ, 0 < V →
      (∃ π : Policy S A, IsDebtPolicy P σ r u V τ π) ∧
      ∀ π : Policy S A, IsDebtPolicy P σ r u V τ π →
        (τ ≤ J P σ u π ∧ OPT P σ r u τ - 1 / V * (1 / 2 + 1 / σ) ≤ J P σ r π) ∧
        ∀ Q : Adversary S A, IsAdversary P σ Q → ∀ n : ℕ, 0 < n → ∀ s : S,
          τ - (1 / (n : ℝ)) * total u π Q n [] s ≤ 4 * √((V + 1 / σ) / n) := by
  have hτ := (feasible_iff hP hσ0 hσ1 u τ).mp hkhathi
  refine ⟨⟨isLUB_rhoStar hP hσ0 hσ1 hr hu hτ, OPT_eq_rhoStar hP hσ0 hσ1 hr hu hτ⟩,
    fun V hV => ⟨exists_debtPolicy hP hσ0 hσ1 r u V τ, fun π hπ => ⟨⟨?_, ?_⟩, ?_⟩⟩⟩
  · exact theorem10b_constraint hP hσ0 hσ1 hr hu hV hτ hπ
  · rw [OPT_eq_rhoStar hP hσ0 hσ1 hr hu hτ]
    exact theorem10b_reward_rhoStar hP hσ0 hσ1 hr hu hV hτ hπ
  · exact fun Q hQ n hn s => theorem10c_expected hP hσ0 hσ1 hr hu hV hτ hπ hQ hn s

/-- **Định lý 10(b), hữu hạn bước, với hằng số tường minh** (A.6c và hai gạch đầu dòng sau đó). Chính
sách nợ an toàn, sau `n` bước, trước mọi đối thủ có nhớ, từ mọi trạng thái đầu:

* (A.6c) `½ 𝔼Y_n² + V (n ρ⋆ - 𝔼∑r_t) ≤ n (½ + 1/σ) + (V + 𝔼Y_n)/σ`;
* `𝔼∑r_t ≥ n (ρ⋆ - (1/V)(½ + 1/σ)) - (1/σ + 1/(2σ²V))`;
* `𝔼∑u_t ≥ n τ - (2/σ + √(2n(V + ½ + 1/σ) + 2V/σ))`. -/
theorem dinh_ly_10b_huu_han {P : S → A → S → ℝ} (hP : IsKernel P) {σ : ℝ} (hσ0 : 0 < σ)
    (hσ1 : σ ≤ 1) {r u : S → A → ℝ} (hr : ∀ s a, 0 ≤ r s a ∧ r s a ≤ 1)
    (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) {τ : ℝ}
    (hkhathi : ∃ w : S → A → ℝ, IsStationary w ∧ τ ≤ gainPi P σ u w) {V : ℝ} (hV : 0 < V)
    {π : Policy S A} (hπ : IsDebtPolicy P σ r u V τ π) {Q : Adversary S A}
    (hQ : IsAdversary P σ Q) (n : ℕ) (s : S) :
    (1 / 2) * expect π Q (fun hist _ => debt τ u hist ^ 2) n [] s +
        V * (n * rhoStar P σ r u τ - total r π Q n [] s) ≤
      n * (1 / 2 + 1 / σ) + (V + expect π Q (fun hist _ => debt τ u hist) n [] s) / σ ∧
    n * (rhoStar P σ r u τ - 1 / V * (1 / 2 + 1 / σ)) - (1 / σ + 1 / (2 * σ ^ 2 * V)) ≤
      total r π Q n [] s ∧
    n * τ - (2 / σ + √(n * (2 * (V + 1 / 2 + 1 / σ)) + 2 * V / σ)) ≤ total u π Q n [] s := by
  have hτ := (feasible_iff hP hσ0 hσ1 u τ).mp hkhathi
  have hτ1 : τ ≤ 1 := hτ.trans (gstar_le hP hσ0 hσ1 fun s a => (hu s a).2)
  have hρ : ∀ l, 0 ≤ l →
      rhoStar P σ r u τ ≤ gstar P σ (fun s a => r s a + l * u s a) - l * τ :=
    fun _ hl => rhoStar_le hP hσ0 hσ1 (fun s a => (hr s a).1) hτ hl
  exact ⟨A6c hP hσ0 hσ1 hr hu hV hτ1 hρ hπ hQ n s,
    theorem10b_reward_finite hP hσ0 hσ1 hr hu hV hτ1 hρ hπ hQ n s,
    theorem10b_constraint_finite hP hσ0 hσ1 hr hu hV hτ hπ hQ n s⟩

/-- **Mệnh đề 11(a) (lưới an toàn)** (mục 6.7, A.7). `B ≥ 1`, `w` là chính sách dừng dự phòng, `π` là
chính sách bất kỳ miễn là chơi `w` mỗi khi nợ từ `B` trở lên.

* Nếu `g_u^w ≥ τ` thì `J_u(π) ≥ τ`.
* Nếu `g_u^w ≥ τ + κ`, `κ > 0`, thì trước mọi đối thủ và với mọi `n`, đặt `D = 1 + 1/σ`:
  `𝔼Y_n ≤ B + D + (D²/κ) ln(1 + 3,6 D²/κ²)`, và tổng phần hụt kỳ vọng `n τ - 𝔼∑u_t` cũng không quá số
  đó, nên mức hụt trung bình chỉ cỡ `1/n`. -/
theorem menh_de_11a {P : S → A → S → ℝ} (hP : IsKernel P) {σ : ℝ} (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    {u : S → A → ℝ} (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) {τ B : ℝ} (hB : 1 ≤ B)
    {w : S → A → ℝ} (hw : IsStationary w) {π : Policy S A} (hπ : IsPolicy π)
    (hluoi : ∀ hist s, B ≤ debt τ u hist → π hist s = w s) :
    (τ ≤ gainPi P σ u w → τ ≤ J P σ u π) ∧
    ∀ κ : ℝ, 0 < κ → τ + κ ≤ gainPi P σ u w →
      ∀ Q : Adversary S A, IsAdversary P σ Q → ∀ (n : ℕ) (s : S),
        expect π Q (fun hist _ => debt τ u hist) n [] s ≤ B + (1 + 1 / σ) +
          (1 + 1 / σ) ^ 2 / κ * Real.log (1 + 3.6 * (1 + 1 / σ) ^ 2 / κ ^ 2) ∧
        n * τ - total u π Q n [] s ≤ B + (1 + 1 / σ) +
          (1 + 1 / σ) ^ 2 / κ * Real.log (1 + 3.6 * (1 + 1 / σ) ^ 2 / κ ^ 2) :=
  ⟨fun hg => prop11a hP hσ0 hσ1 hu hB hw hg hπ hluoi, fun _ hκ hg _ hQ n s =>
    ⟨prop11a_debt_le hP hσ0 hσ1 hu hB hw hκ hg hπ hluoi hQ n s,
      prop11a_shortfall hP hσ0 hσ1 hu hB hw hκ hg hπ hluoi hQ n s⟩⟩

end RCAMDP
