import RCAMDP.Lemma1

/-!
# Định lý 10 (mục 6.7, Phụ lục A.6)

* (a) Không chính sách nào vượt được `ρ⋆`: `theorem10a`.
* (b) Chính sách nợ an toàn: bất đẳng thức hữu hạn bước (A.6c), rồi `theorem10b_reward`,
  `theorem10b_constraint`.
* Ghép hai chiều: `isLUB_rhoStar`, `OPT_eq_rhoStar`.
-/

set_option linter.unusedSectionVars false

open Filter Topology

namespace RCAMDP

variable {S A : Type*} [Fintype S] [Fintype A] [Nonempty S] [Nonempty A]
variable {P : S → A → S → ℝ} {σ : ℝ}

/-! ## (a) Cận trên -/

/-- Với mỗi phần thưởng `c` có **một mô hình cố định** `W` trong tập bất định (kẻ đạt cực tiểu của
bias tối ưu) sao cho, trước `W`, không chính sách nào thu được quá `n g⋆_c + (h(s) - min h)` sau `n`
bước. -/
theorem exists_kernel_total_le (hP : IsKernel P) (hσ0 : 0 ≤ σ) {c : S → A → ℝ} {g : ℝ} {h : S → ℝ}
    (hs : IsSolOpt P σ c g h) :
    ∃ W : S → A → S → ℝ, (∀ s a, W s a ∈ Ball σ (P s a)) ∧
      ∀ π : Policy S A, IsPolicy π → ∀ (n : ℕ) (hist : Hist S A) (s : S),
        total c π (fun _ => W) n hist s ≤ n * g + (h s - ⨅ t, h t) := by
  choose W hW hWv using fun s a => exists_worst hσ0 (hP s a) h
  refine ⟨W, hW, fun π hπ n hist s => ?_⟩
  have hQ : IsAdversary P σ (fun _ => W : Adversary S A) := fun _ s a => hW s a
  have h1 := total_add_expect_le hπ hQ (c := c) (f := fun _ s => h s) (K := g)
    (fun hist s => avg_le (hπ hist s) fun a _ => by
      rw [hWv s a]
      have h2 := le_ciSup' (fun a => c s a + worst σ (P s a) h) a
      have h3 : g + h s = ⨆ a, (c s a + worst σ (P s a) h) := hs s
      linarith) n hist s
  have h4 := expect_mono hπ hQ (f := fun _ _ => ⨅ t, h t) (g := fun _ s => h s)
    (fun _ s => ciInf_le' h s) n hist s
  rw [expect_const hπ hQ] at h4
  linarith

/-- **Định lý 10(a), bất đẳng thức chính.** Với mọi chính sách (kể cả có nhớ) và mọi `λ ≥ 0`:
`J_r(π) + λ J_u(π) ≤ g⋆_{r+λu}`. Không cần giả thiết gì về dấu hay độ lớn của `r, u`. -/
theorem theorem10a (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (r u : S → A → ℝ)
    {π : Policy S A} (hπ : IsPolicy π) {l : ℝ} (hl : 0 ≤ l) :
    J P σ r π + l * J P σ u π ≤ gstar P σ (fun s a => r s a + l * u s a) := by
  obtain ⟨h, hs⟩ := gstar_spec hP hσ0 hσ1 (fun s a => r s a + l * u s a)
  obtain ⟨W, hW, hWt⟩ := exists_kernel_total_le hP hσ0.le hs
  obtain ⟨s⟩ := ‹Nonempty S›
  have hQ : IsAdversary P σ (fun _ => W : Adversary S A) := fun _ s a => hW s a
  refine J_add_mul_J_le hP hσ0.le hπ hl (d := h s - ⨅ t, h t) s fun n => ⟨fun _ => W, hQ, ?_⟩
  have h1 := hWt π hπ n [] s
  have h2 : (fun s a => r s a + l * u s a) = fun s a => 1 * r s a + l * u s a + 0 := by
    ext s a; ring
  have h3 := total_lin hπ hQ 1 l 0 r u n [] s
  rw [← h2] at h3
  linarith

/-- Hệ quả: `J_c(π) ≤ g⋆_c` với mọi chính sách. -/
theorem J_le_gstar (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (c : S → A → ℝ)
    {π : Policy S A} (hπ : IsPolicy π) : J P σ c π ≤ gstar P σ c := by
  simpa using theorem10a hP hσ0 hσ1 c c hπ le_rfl

/-- Có chính sách dừng tất định đạt đúng `g⋆_c`. -/
theorem exists_stationary_optimal (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (c : S → A → ℝ) :
    ∃ f : S → A, ∃ w : S → A → ℝ, IsStationary w ∧ (∀ s, w s (f s) = 1) ∧
      gainPi P σ c w = gstar P σ c := by
  classical
  obtain ⟨h, hs⟩ := gstar_spec hP hσ0 hσ1 c
  choose f hf using fun s =>
    exists_eq_ciSup_of_finite (f := fun a => c s a + worst σ (P s a) h)
  have hw : IsStationary fun s a => if a = f s then (1 : ℝ) else 0 := fun s =>
    ⟨fun a => by dsimp only; split_ifs <;> norm_num, by simp⟩
  refine ⟨f, fun s a => if a = f s then 1 else 0, hw, fun s => by simp,
    gainPi_eq hP hσ0 hσ1 hw (h := h) fun s => ?_⟩
  have h1 : LPi P σ c (fun s a => if a = f s then 1 else 0) h s =
      c s (f s) + worst σ (P s (f s)) h := by simp [LPi]
  rw [h1]
  exact (hs s).trans (hf s).symm

/-- `g⋆_c` đúng là "gain bền vững lớn nhất khi chỉ có một phần thưởng `c`" (Định lý 10): lớn nhất
trong mọi chính sách, kể cả có nhớ, và đạt được. -/
theorem gstar_isGreatest (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (c : S → A → ℝ) :
    IsGreatest {x | ∃ π : Policy S A, IsPolicy π ∧ x = J P σ c π} (gstar P σ c) := by
  constructor
  · obtain ⟨-, w, hw, -, hg⟩ := exists_stationary_optimal hP hσ0 hσ1 c
    exact ⟨stat w, isPolicy_stat hw, by rw [J_stat hP hσ0 hσ1 hw, hg]⟩
  · rintro _ ⟨π, hπ, rfl⟩
    exact J_le_gstar hP hσ0 hσ1 c hπ

/-- Giả thiết khả thi của báo cáo ("có chính sách dừng đạt `g_u^π ≥ τ`") tương đương `g⋆_u ≥ τ`. -/
theorem feasible_iff (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (u : S → A → ℝ) (τ : ℝ) :
    (∃ w : S → A → ℝ, IsStationary w ∧ τ ≤ gainPi P σ u w) ↔ τ ≤ gstar P σ u := by
  constructor
  · rintro ⟨w, hw, hτ⟩
    rw [← J_stat hP hσ0 hσ1 hw] at hτ
    exact hτ.trans (J_le_gstar hP hσ0 hσ1 u (isPolicy_stat hw))
  · intro hτ
    obtain ⟨-, w, hw, -, hg⟩ := exists_stationary_optimal hP hσ0 hσ1 u
    exact ⟨w, hw, hg ▸ hτ⟩

/-! ## Tính chất của `ρ⋆` -/

section Rho
variable {r u : S → A → ℝ} {τ : ℝ}

theorem zero_le_dual (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hr : ∀ s a, 0 ≤ r s a)
    (hτ : τ ≤ gstar P σ u) {l : ℝ} (hl : 0 ≤ l) :
    0 ≤ gstar P σ (fun s a => r s a + l * u s a) - l * τ := by
  have h1 := gstar_le_add hP hσ0 hσ1 (c := fun s a => l * u s a)
    (c' := fun s a => r s a + l * u s a) (e := 0) (fun s a => by linarith [hr s a])
  rw [gstar_const_mul hP hσ0 hσ1 u hl] at h1
  have h2 := mul_le_mul_of_nonneg_left hτ hl
  linarith

theorem rhoStar_le (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hr : ∀ s a, 0 ≤ r s a)
    (hτ : τ ≤ gstar P σ u) {l : ℝ} (hl : 0 ≤ l) :
    rhoStar P σ r u τ ≤ gstar P σ (fun s a => r s a + l * u s a) - l * τ := by
  refine csInf_le ⟨0, ?_⟩ ⟨l, hl, rfl⟩
  rintro _ ⟨l', hl', rfl⟩
  exact zero_le_dual hP hσ0 hσ1 hr hτ hl'

theorem le_rhoStar {x : ℝ}
    (h : ∀ l, 0 ≤ l → x ≤ gstar P σ (fun s a => r s a + l * u s a) - l * τ) :
    x ≤ rhoStar P σ r u τ := by
  refine le_csInf ⟨_, 0, le_rfl, rfl⟩ ?_
  rintro _ ⟨l, hl, rfl⟩
  exact h l hl

/-- `ρ⋆ ≥ 0` (dùng trong phần ràng buộc của A.6(b)); cần giả thiết khả thi. -/
theorem rhoStar_nonneg (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hr : ∀ s a, 0 ≤ r s a)
    (hτ : τ ≤ gstar P σ u) : 0 ≤ rhoStar P σ r u τ :=
  le_rhoStar fun _ hl => zero_le_dual hP hσ0 hσ1 hr hτ hl

/-- **Định lý 10(a).** Mọi chính sách giữ được ràng buộc đều có `J_r(π) ≤ ρ⋆`. -/
theorem theorem10a_rhoStar (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) {π : Policy S A}
    (hπ : IsPolicy π) (hu : τ ≤ J P σ u π) : J P σ r π ≤ rhoStar P σ r u τ := by
  refine le_rhoStar fun l hl => ?_
  have h1 := theorem10a hP hσ0 hσ1 r u hπ hl
  have h2 := mul_le_mul_of_nonneg_left hu hl
  linarith

end Rho

/-! ## (b) Nợ an toàn -/

section Debt
omit [Fintype S] [Fintype A] [Nonempty S] [Nonempty A]
variable {u : S → A → ℝ} {τ : ℝ}

@[simp] theorem debt_nil : debt τ u ([] : Hist S A) = 0 := rfl

/-- `Y_{t+1} = max {0, Y_t + τ - u(s_t,a_t)}`. -/
theorem debt_append (hist : Hist S A) (s : S) (a : A) :
    debt τ u (hist ++ [(s, a)]) = max 0 (debt τ u hist + τ - u s a) := by
  simp [debt, List.foldl_append]

theorem foldl_debt_nonneg (hist : Hist S A) (y : ℝ) (hy : 0 ≤ y) :
    0 ≤ hist.foldl (fun y x => max 0 (y + τ - u x.1 x.2)) y := by
  induction hist generalizing y with
  | nil => exact hy
  | cons x l ih => exact ih _ (le_max_left _ _)

theorem debt_nonneg (hist : Hist S A) : 0 ≤ debt τ u hist := foldl_debt_nonneg hist 0 le_rfl

/-- Khi `τ ≤ 0` thì nợ luôn bằng 0. -/
theorem debt_eq_zero (hτ : τ ≤ 0) (hu : ∀ s a, 0 ≤ u s a) (hist : Hist S A) :
    debt τ u hist = 0 := by
  unfold debt
  induction hist with
  | nil => rfl
  | cons x l ih =>
    have h1 : max 0 (0 + τ - u x.1 x.2) = 0 := max_eq_left (by linarith [hu x.1 x.2])
    rw [List.foldl_cons, h1]
    exact ih

theorem debt_ge (hist : Hist S A) (s : S) (a : A) :
    debt τ u hist + τ - u s a ≤ debt τ u (hist ++ [(s, a)]) := by
  rw [debt_append]; exact le_max_right _ _

/-- Mỗi bước nợ đổi không quá 1. -/
theorem debt_diff (hτ1 : τ ≤ 1) (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hist : Hist S A)
    (s : S) (a : A) : |debt τ u (hist ++ [(s, a)]) - debt τ u hist| ≤ 1 := by
  rcases le_total τ 0 with h0 | h0
  · rw [debt_eq_zero h0 (fun s a => (hu s a).1), debt_eq_zero h0 (fun s a => (hu s a).1)]
    simp
  · have h1 := debt_nonneg (τ := τ) (u := u) hist
    have h2 := hu s a
    rw [debt_append, abs_le]
    rcases max_cases 0 (debt τ u hist + τ - u s a) with ⟨h3, h4⟩ | ⟨h3, h4⟩ <;> rw [h3] <;>
      constructor <;> linarith

/-- `Y_{t+1}² ≤ Y_t² + 2 Y_t (τ - u_t) + 1`. -/
theorem debt_sq (hτ1 : τ ≤ 1) (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hist : Hist S A)
    (s : S) (a : A) : debt τ u (hist ++ [(s, a)]) ^ 2 ≤
      debt τ u hist ^ 2 + 2 * debt τ u hist * (τ - u s a) + 1 := by
  rcases le_total τ 0 with h0 | h0
  · rw [debt_eq_zero h0 (fun s a => (hu s a).1), debt_eq_zero h0 (fun s a => (hu s a).1)]
    norm_num
  · have h2 := hu s a
    have h5 : (τ - u s a) ^ 2 ≤ 1 := by
      rw [sq_le_one_iff_abs_le_one, abs_le]
      constructor <;> linarith
    rw [debt_append]
    rcases max_cases 0 (debt τ u hist + τ - u s a) with ⟨h3, h4⟩ | ⟨h3, h4⟩ <;> rw [h3]
    · nlinarith [sq_nonneg (debt τ u hist + τ - u s a)]
    · nlinarith

end Debt

/-- Trên từng lần chạy `∑ (τ - u_t) ≤ Y_n`; lấy kỳ vọng: `n τ - 𝔼[∑ u_t] ≤ 𝔼 Y_n`. Đúng với mọi
chính sách và mọi đối thủ. -/
theorem constraint_le_expect_debt {π : Policy S A} {Q : Adversary S A} (hπ : IsPolicy π)
    (hQ : IsAdversary P σ Q) (τ : ℝ) (u : S → A → ℝ) (n : ℕ) (s : S) :
    n * τ - total u π Q n [] s ≤ expect π Q (fun hist _ => debt τ u hist) n [] s := by
  have h1 := total_add_expect_le hπ hQ (c := fun s a => (-1) * u s a + 0 * u s a + τ)
    (f := fun hist _ => (-1) * debt τ u hist + 0 * debt τ u hist + 0) (K := 0)
    (fun hist s => avg_le (hπ hist s) fun a _ => by
      have h2 : ∑ t, Q hist s a t * ((-1) * debt τ u (hist ++ [(s, a)]) +
          0 * debt τ u (hist ++ [(s, a)]) + 0) = -debt τ u (hist ++ [(s, a)]) := by
        rw [← Finset.sum_mul, (hQ hist s a).2.1]; ring
      rw [h2]
      linarith [debt_ge (τ := τ) (u := u) hist s a]) n [] s
  rw [total_lin hπ hQ, expect_lin hπ hQ (-1) 0 0 (fun hist _ => debt τ u hist)
    (fun hist _ => debt τ u hist), debt_nil] at h1
  linarith

/-- `(𝔼 f)² ≤ 𝔼 f²`. -/
theorem sq_expect_le {π : Policy S A} {Q : Adversary S A} (hπ : IsPolicy π)
    (hQ : IsAdversary P σ Q) (f : Hist S A → S → ℝ) (n : ℕ) (hist : Hist S A) (s : S) :
    expect π Q f n hist s ^ 2 ≤ expect π Q (fun hist s => f hist s ^ 2) n hist s := by
  obtain ⟨x, hx⟩ : ∃ x, x = expect π Q f n hist s := ⟨_, rfl⟩
  have h1 := expect_mono hπ hQ (f := fun _ _ => 0)
    (g := fun hist s => 1 * f hist s ^ 2 + (-2 * x) * f hist s + x ^ 2)
    (fun hist s => by nlinarith [sq_nonneg (f hist s - x)]) n hist s
  rw [expect_const hπ hQ, expect_lin hπ hQ 1 (-2 * x) (x ^ 2) (fun hist s => f hist s ^ 2) f,
    ← hx] at h1
  rw [← hx]
  nlinarith

/-! ## (b) Thế năng -/

section Potential
variable {r u : S → A → ℝ} {V τ : ℝ}

/-- Bias tối ưu của phần thưởng gộp `V r + Y u`, chuẩn hóa theo điểm bất động (`IsFix`). -/
noncomputable def Hmix (P : S → A → S → ℝ) (σ : ℝ) (r u : S → A → ℝ) (V Y : ℝ) : S → ℝ :=
  Classical.epsilon fun H => IsFix P σ (fun _ x => ⨆ a, x a) (mix V Y r u) H

theorem Hmix_spec (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (r u : S → A → ℝ) (V Y : ℝ) :
    IsFix P σ (fun _ x => ⨆ a, x a) (mix V Y r u) (Hmix P σ r u V Y) :=
  Classical.epsilon_spec (p := fun H => IsFix P σ (fun _ x => ⨆ a, x a) (mix V Y r u) H)
    (exists_fix hP hσ0 hσ1 isAgg_opt _)

theorem Hmix_nonneg (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hr : ∀ s a, 0 ≤ r s a)
    (hu : ∀ s a, 0 ≤ u s a) (hV : 0 ≤ V) {Y : ℝ} (hY : 0 ≤ Y) (s : S) :
    0 ≤ Hmix P σ r u V Y s :=
  (Hmix_spec hP hσ0 hσ1 r u V Y).nonneg hP hσ0 hσ1 isAgg_opt
    (fun s a => add_nonneg (mul_nonneg hV (hr s a)) (mul_nonneg hY (hu s a))) s

theorem Hmix_le (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hr : ∀ s a, r s a ≤ 1)
    (hu : ∀ s a, u s a ≤ 1) (hV : 0 ≤ V) {Y : ℝ} (hY : 0 ≤ Y) (s : S) :
    Hmix P σ r u V Y s ≤ (V + Y) / σ :=
  (Hmix_spec hP hσ0 hσ1 r u V Y).le_div hP hσ0 hσ1 isAgg_opt
    (fun s a => by
      have h1 := mul_le_mul_of_nonneg_left (hr s a) hV
      have h2 := mul_le_mul_of_nonneg_left (hu s a) hY
      unfold mix
      linarith) s

theorem Hmix_lip (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (Y Y' : ℝ) (s : S) :
    Hmix P σ r u V Y s ≤ Hmix P σ r u V Y' s + |Y - Y'| / σ :=
  (Hmix_spec hP hσ0 hσ1 r u V Y).le hP hσ0 hσ1 isAgg_opt (Hmix_spec hP hσ0 hσ1 r u V Y')
    (fun s a => by
      have h1 : (Y - Y') * u s a ≤ |Y - Y'| * u s a :=
        mul_le_mul_of_nonneg_right (le_abs_self _) (hu s a).1
      have h2 : |Y - Y'| * u s a ≤ |Y - Y'| := mul_le_of_le_one_right (abs_nonneg _) (hu s a).2
      unfold mix
      linarith) s

/-- `g⋆_{V r + Y u} = V g⋆_{r + (Y/V) u} ≥ V ρ + Y τ`. -/
theorem le_gstar_mix (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hV : 0 < V) {ρ : ℝ}
    (hρ : ∀ l, 0 ≤ l → ρ ≤ gstar P σ (fun s a => r s a + l * u s a) - l * τ) {Y : ℝ}
    (hY : 0 ≤ Y) : V * ρ + Y * τ ≤ gstar P σ (mix V Y r u) := by
  have h1 : mix V Y r u = fun s a => V * (r s a + Y / V * u s a) := by
    ext s a
    unfold mix
    field_simp
  rw [h1, gstar_const_mul hP hσ0 hσ1 _ hV.le]
  have h2 := mul_le_mul_of_nonneg_left (hρ (Y / V) (div_nonneg hY hV.le)) hV.le
  have h3 : V * (Y / V * τ) = Y * τ := by field_simp
  rw [mul_sub, h3] at h2
  linarith

/-- Chính sách chọn hành động tối ưu cho phần thưởng gộp nên với mọi hàng `q` mà đối thủ có thể
dùng: `c_t(s_t,a_t) + qᵀH_t ≥ g⋆_{c_t} + H_t(s_t)`. -/
theorem greedy_le (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) {π : Policy S A}
    (hπ : IsDebtPolicy P σ r u V τ π) {hist : Hist S A} {s : S} {a : A} (ha : π hist s a ≠ 0)
    {q : S → ℝ} (hq : q ∈ Ball σ (P s a)) :
    gstar P σ (mix V (debt τ u hist) r u) + Hmix P σ r u V (debt τ u hist) s ≤
      mix V (debt τ u hist) r u s a + ∑ t, q t * Hmix P σ r u V (debt τ u hist) t := by
  obtain ⟨g, h, hs, hmax⟩ := hπ.greedy hist s a ha
  have hH := (Hmix_spec hP hσ0 hσ1 r u V (debt τ u hist)).isSol isAgg_opt
  obtain ⟨k, hk⟩ := bias_unique hP hσ0 hσ1 isAgg_opt hs hH
  have h1 : g + h s ≤ mix V (debt τ u hist) r u s a + worst σ (P s a) h :=
    (hs s).trans_le (ciSup_le hmax)
  have h2 : h = fun t => Hmix P σ r u V (debt τ u hist) t + k := funext hk
  rw [gstar_eq hP hσ0 hσ1 hs]
  rw [h2, worst_add_const hσ0.le (hP s a)] at h1
  simp only at h1
  linarith [worst_le hq (Hmix P σ r u V (debt τ u hist))]

/-- (A.6b) cùng với phần tăng của `½Y²` và phần đổi bias `1/σ`: một bước của thế năng
`½ Y_t² - H_t(s_t)`. -/
theorem drift_step (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hV : 0 < V) (hτ1 : τ ≤ 1) {ρ : ℝ}
    (hρ : ∀ l, 0 ≤ l → ρ ≤ gstar P σ (fun s a => r s a + l * u s a) - l * τ)
    {π : Policy S A} (hπ : IsDebtPolicy P σ r u V τ π) {Q : Adversary S A}
    (hQ : IsAdversary P σ Q) (hist : Hist S A) (s : S) :
    ∑ a, π hist s a * (((-V) * r s a + 0 * r s a + V * ρ) + ∑ t, Q hist s a t *
        ((1 / 2) * debt τ u (hist ++ [(s, a)]) ^ 2 -
          Hmix P σ r u V (debt τ u (hist ++ [(s, a)])) t)) ≤
      ((1 / 2) * debt τ u hist ^ 2 - Hmix P σ r u V (debt τ u hist) s) + (1 / 2 + 1 / σ) := by
  refine avg_le (hπ.isPolicy hist s) fun a ha => ?_
  have hq := hQ hist s a
  obtain ⟨Y, hY⟩ : ∃ Y, Y = debt τ u hist := ⟨_, rfl⟩
  obtain ⟨Y', hY'⟩ : ∃ Y', Y' = debt τ u (hist ++ [(s, a)]) := ⟨_, rfl⟩
  have h1 := greedy_le hP hσ0 hσ1 hπ ha hq
  have h2 := le_gstar_mix hP hσ0 hσ1 hV hρ (debt_nonneg (τ := τ) (u := u) hist)
  have h3 := debt_sq hτ1 hu hist s a
  have h4 := debt_diff hτ1 hu hist s a
  have h5 : ∑ t, Q hist s a t * Hmix P σ r u V (debt τ u hist) t ≤
      ∑ t, Q hist s a t * Hmix P σ r u V (debt τ u (hist ++ [(s, a)])) t + 1 / σ := by
    rw [← sum_add_const hq.2.1]
    refine sum_le_sum_of_weight hq.1 fun t => ?_
    refine (Hmix_lip hP hσ0 hσ1 hu _ (debt τ u (hist ++ [(s, a)])) t).trans ?_
    rw [abs_sub_comm]
    have := div_le_div_of_nonneg_right h4 hσ0.le
    linarith
  have h6 : ∑ t, Q hist s a t * ((1 / 2) * debt τ u (hist ++ [(s, a)]) ^ 2 -
        Hmix P σ r u V (debt τ u (hist ++ [(s, a)])) t) =
      (1 / 2) * debt τ u (hist ++ [(s, a)]) ^ 2 -
        ∑ t, Q hist s a t * Hmix P σ r u V (debt τ u (hist ++ [(s, a)])) t := by
    simp only [mul_sub, Finset.sum_sub_distrib]
    rw [← Finset.sum_mul, hq.2.1, one_mul]
  rw [h6]
  have h7 : mix V (debt τ u hist) r u s a = V * r s a + debt τ u hist * u s a := rfl
  rw [h7] at h1
  rw [← hY, ← hY'] at *
  nlinarith

/-- **(A.6c)**, với đúng các hằng số của báo cáo. Đúng với mọi `n`, mọi trạng thái đầu, mọi đối thủ
có nhớ; `ρ` là số bất kỳ không vượt `g⋆_{r+λu} - λτ` với mọi `λ ≥ 0` (chẳng hạn `ρ⋆`). -/
theorem A6c (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hr : ∀ s a, 0 ≤ r s a ∧ r s a ≤ 1)
    (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hV : 0 < V) (hτ1 : τ ≤ 1) {ρ : ℝ}
    (hρ : ∀ l, 0 ≤ l → ρ ≤ gstar P σ (fun s a => r s a + l * u s a) - l * τ)
    {π : Policy S A} (hπ : IsDebtPolicy P σ r u V τ π) {Q : Adversary S A}
    (hQ : IsAdversary P σ Q) (n : ℕ) (s : S) :
    (1 / 2) * expect π Q (fun hist _ => debt τ u hist ^ 2) n [] s +
        V * (n * ρ - total r π Q n [] s) ≤
      n * (1 / 2 + 1 / σ) + (V + expect π Q (fun hist _ => debt τ u hist) n [] s) / σ := by
  have hp := hπ.isPolicy
  have h1 := total_add_expect_le hp hQ
    (f := fun hist s => (1 / 2) * debt τ u hist ^ 2 - Hmix P σ r u V (debt τ u hist) s)
    (fun hist s => drift_step hP hσ0 hσ1 hu hV hτ1 hρ hπ hQ hist s) n [] s
  rw [total_lin hp hQ, debt_nil] at h1
  have h2 := Hmix_nonneg hP hσ0 hσ1 (fun s a => (hr s a).1) (fun s a => (hu s a).1) hV.le
    (le_refl (0 : ℝ)) s
  have h3 := expect_mono hp hQ
    (f := fun hist _ => (1 / 2) * debt τ u hist ^ 2 + (-1 / σ) * debt τ u hist + (-V / σ))
    (g := fun hist s => (1 / 2) * debt τ u hist ^ 2 - Hmix P σ r u V (debt τ u hist) s)
    (fun hist s => by
      have h4 := Hmix_le hP hσ0 hσ1 (fun s a => (hr s a).2) (fun s a => (hu s a).2) hV.le
        (debt_nonneg (τ := τ) (u := u) hist) s
      have h5 : (V + debt τ u hist) / σ = -((-1 / σ) * debt τ u hist + (-V / σ)) := by ring
      rw [h5] at h4
      linarith) n [] s
  rw [expect_lin hp hQ (1 / 2) (-1 / σ) (-V / σ) (fun hist _ => debt τ u hist ^ 2)
    (fun hist _ => debt τ u hist)] at h3
  have h6 : (V + expect π Q (fun hist _ => debt τ u hist) n [] s) / σ =
      -((-1 / σ) * expect π Q (fun hist _ => debt τ u hist) n [] s + (-V / σ)) := by ring
  rw [h6]
  nlinarith

/-! ## (b) Kết luận hữu hạn bước -/

theorem quad_bound {x b K : ℝ} (hb : 0 ≤ b) (hK : 0 ≤ K) (h : x ^ 2 ≤ K + 2 * b * x) :
    x ≤ 2 * b + √K := by
  have h0 := Real.sqrt_nonneg K
  have h1 : (x - b) ^ 2 ≤ (√K + b) ^ 2 := by
    nlinarith [Real.sq_sqrt hK, mul_nonneg hb h0]
  have h2 := abs_le_of_sq_le_sq h1 (by positivity)
  linarith [(abs_le.mp h2).2]

/-- **Định lý 10(b), phần thưởng, hữu hạn bước.** Sau `n` bước, trước mọi đối thủ:
`𝔼[∑ r_t] ≥ n (ρ - (1/V)(½ + 1/σ)) - (1/σ + 1/(2σ²V))`. -/
theorem theorem10b_reward_finite (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hr : ∀ s a, 0 ≤ r s a ∧ r s a ≤ 1) (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hV : 0 < V)
    (hτ1 : τ ≤ 1) {ρ : ℝ}
    (hρ : ∀ l, 0 ≤ l → ρ ≤ gstar P σ (fun s a => r s a + l * u s a) - l * τ)
    {π : Policy S A} (hπ : IsDebtPolicy P σ r u V τ π) {Q : Adversary S A}
    (hQ : IsAdversary P σ Q) (n : ℕ) (s : S) :
    n * (ρ - 1 / V * (1 / 2 + 1 / σ)) - (1 / σ + 1 / (2 * σ ^ 2 * V)) ≤ total r π Q n [] s := by
  have h1 := A6c hP hσ0 hσ1 hr hu hV hτ1 hρ hπ hQ n s
  have h2 := sq_expect_le hπ.isPolicy hQ (fun hist _ => debt τ u hist) n [] s
  obtain ⟨e, he⟩ : ∃ e, e = expect π Q (fun hist _ => debt τ u hist) n [] s := ⟨_, rfl⟩
  rw [← he] at h1 h2
  have h3 : e / σ - (1 / 2) * e ^ 2 ≤ 1 / (2 * σ ^ 2) := by
    have h4 : 1 / (2 * σ ^ 2) - (e / σ - (1 / 2) * e ^ 2) = (1 / 2) * (e - 1 / σ) ^ 2 := by
      field_simp; ring
    have h5 := sq_nonneg (e - 1 / σ)
    linarith
  have h6 : V * (n * (ρ - 1 / V * (1 / 2 + 1 / σ)) - (1 / σ + 1 / (2 * σ ^ 2 * V))) =
      V * (n * ρ) - n * (1 / 2 + 1 / σ) - V / σ - 1 / (2 * σ ^ 2) := by
    field_simp
    ring
  refine le_of_mul_le_mul_left ?_ hV
  rw [h6]
  rw [add_div] at h1
  linarith

/-- Cận bậc hai của nợ, dạng trong báo cáo: `√(𝔼 Y_n²) ≤ 2/σ + √(2n(V + ½ + 1/σ) + 2V/σ)`. -/
theorem sqrt_expect_sq_debt_le (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hr : ∀ s a, 0 ≤ r s a ∧ r s a ≤ 1) (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hV : 0 < V)
    (hτ : τ ≤ gstar P σ u) {π : Policy S A} (hπ : IsDebtPolicy P σ r u V τ π)
    {Q : Adversary S A} (hQ : IsAdversary P σ Q) (n : ℕ) (s : S) :
    √(expect π Q (fun hist _ => debt τ u hist ^ 2) n [] s) ≤
      2 / σ + √(n * (2 * (V + 1 / 2 + 1 / σ)) + 2 * V / σ) := by
  have hτ1 : τ ≤ 1 := hτ.trans (gstar_le hP hσ0 hσ1 fun s a => (hu s a).2)
  have h1 := A6c hP hσ0 hσ1 hr hu hV hτ1 (ρ := 0)
    (fun l hl => zero_le_dual hP hσ0 hσ1 (fun s a => (hr s a).1) hτ hl) hπ hQ n s
  have h2 := sq_expect_le hπ.isPolicy hQ (fun hist _ => debt τ u hist) n [] s
  have h3 := total_le hπ.isPolicy hQ (fun s a => (hr s a).2) n [] s
  obtain ⟨e, he⟩ : ∃ e, e = expect π Q (fun hist _ => debt τ u hist) n [] s := ⟨_, rfl⟩
  obtain ⟨M, hM⟩ : ∃ M, M = expect π Q (fun hist _ => debt τ u hist ^ 2) n [] s := ⟨_, rfl⟩
  rw [← he, ← hM] at h1
  rw [← he, ← hM] at h2
  rw [← hM]
  have hM0 : 0 ≤ M := (sq_nonneg e).trans h2
  have h4 : e ≤ √M := Real.le_sqrt_of_sq_le h2
  have h5 : e / σ ≤ √M / σ := div_le_div_of_nonneg_right h4 hσ0.le
  have h6 : V * total r π Q n [] s ≤ V * (n * 1) := mul_le_mul_of_nonneg_left h3 hV.le
  have h7 : √M ≤ 2 * (1 / σ) + √(n * (2 * (V + 1 / 2 + 1 / σ)) + 2 * V / σ) := by
    refine quad_bound (by positivity) (by positivity) ?_
    rw [Real.sq_sqrt hM0]
    have h8 : 2 * (1 / σ) * √M = 2 * (√M / σ) := by ring
    have h9 : 2 * V / σ = 2 * (V / σ) := by ring
    rw [h8, h9]
    rw [add_div] at h1
    linarith
  have h10 : 2 * (1 / σ) = 2 / σ := by ring
  rwa [h10] at h7

/-- **Định lý 10(b) và 10(c), ràng buộc, hữu hạn bước.** Sau `n` bước, trước mọi đối thủ, tổng phần
hụt kỳ vọng so với `n τ` không quá `2/σ + √(2n(V + ½ + 1/σ) + 2V/σ)`. -/
theorem theorem10b_constraint_finite (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hr : ∀ s a, 0 ≤ r s a ∧ r s a ≤ 1) (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hV : 0 < V)
    (hτ : τ ≤ gstar P σ u) {π : Policy S A} (hπ : IsDebtPolicy P σ r u V τ π)
    {Q : Adversary S A} (hQ : IsAdversary P σ Q) (n : ℕ) (s : S) :
    n * τ - (2 / σ + √(n * (2 * (V + 1 / 2 + 1 / σ)) + 2 * V / σ)) ≤ total u π Q n [] s := by
  have h1 := constraint_le_expect_debt hπ.isPolicy hQ τ u n s
  have h2 := sqrt_expect_sq_debt_le hP hσ0 hσ1 hr hu hV hτ hπ hQ n s
  have h3 := Real.le_sqrt_of_sq_le
    (sq_expect_le hπ.isPolicy hQ (fun hist _ => debt τ u hist) n [] s)
  linarith

theorem sqrt_lin_le {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (n : ℕ) :
    √(n * a + b) ≤ √b + √a * √(n : ℝ) := by
  have h0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  rw [Real.sqrt_le_left (by positivity)]
  have h1 : 0 ≤ √b * (√a * √(n : ℝ)) := by positivity
  calc n * a + b = √b ^ 2 + √a ^ 2 * √(n : ℝ) ^ 2 := by
        rw [Real.sq_sqrt ha, Real.sq_sqrt hb, Real.sq_sqrt h0]; ring
    _ ≤ (√b + √a * √(n : ℝ)) ^ 2 := by nlinarith

/-! ## (b) Kết luận dài hạn -/

/-- **Định lý 10(b), phần thưởng.** `J_r(π) ≥ ρ - (1/V)(½ + 1/σ)` với mọi `ρ` không vượt
`g⋆_{r+λu} - λτ`, `λ ≥ 0`. -/
theorem theorem10b_reward (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hr : ∀ s a, 0 ≤ r s a ∧ r s a ≤ 1) (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hV : 0 < V)
    (hτ1 : τ ≤ 1) {ρ : ℝ}
    (hρ : ∀ l, 0 ≤ l → ρ ≤ gstar P σ (fun s a => r s a + l * u s a) - l * τ)
    {π : Policy S A} (hπ : IsDebtPolicy P σ r u V τ π) :
    ρ - 1 / V * (1 / 2 + 1 / σ) ≤ J P σ r π :=
  le_J hP hσ0.le hπ.isPolicy (d := 1 / σ + 1 / (2 * σ ^ 2 * V)) (e := 0) fun Q hQ n s => by
    have := theorem10b_reward_finite hP hσ0 hσ1 hr hu hV hτ1 hρ hπ hQ n s
    linarith

/-- **Định lý 10(b), phần thưởng, với `ρ⋆`.** -/
theorem theorem10b_reward_rhoStar (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hr : ∀ s a, 0 ≤ r s a ∧ r s a ≤ 1) (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hV : 0 < V)
    (hτ : τ ≤ gstar P σ u) {π : Policy S A} (hπ : IsDebtPolicy P σ r u V τ π) :
    rhoStar P σ r u τ - 1 / V * (1 / 2 + 1 / σ) ≤ J P σ r π :=
  theorem10b_reward hP hσ0 hσ1 hr hu hV
    (hτ.trans (gstar_le hP hσ0 hσ1 fun s a => (hu s a).2))
    (fun _ hl => rhoStar_le hP hσ0 hσ1 (fun s a => (hr s a).1) hτ hl) hπ

/-- **Định lý 10(b), ràng buộc.** `J_u(π) ≥ τ`. -/
theorem theorem10b_constraint (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hr : ∀ s a, 0 ≤ r s a ∧ r s a ≤ 1) (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hV : 0 < V)
    (hτ : τ ≤ gstar P σ u) {π : Policy S A} (hπ : IsDebtPolicy P σ r u V τ π) :
    τ ≤ J P σ u π :=
  le_J hP hσ0.le hπ.isPolicy (d := 2 / σ + √(2 * V / σ)) (e := √(2 * (V + 1 / 2 + 1 / σ)))
    fun Q hQ n s => by
      have h1 := theorem10b_constraint_finite hP hσ0 hσ1 hr hu hV hτ hπ hQ n s
      have h2 := sqrt_lin_le (a := 2 * (V + 1 / 2 + 1 / σ)) (b := 2 * V / σ)
        (by positivity) (by positivity) n
      linarith

/-! ## Chính sách nợ an toàn tồn tại -/

/-- Với mọi `V, τ` đều có chính sách nợ an toàn (tất định). -/
theorem exists_debtPolicy (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (r u : S → A → ℝ)
    (V τ : ℝ) : ∃ π : Policy S A, IsDebtPolicy P σ r u V τ π := by
  classical
  choose f hf using fun (hist : Hist S A) (s : S) => Finite.exists_max fun a =>
    mix V (debt τ u hist) r u s a + worst σ (P s a) (Hmix P σ r u V (debt τ u hist))
  refine ⟨fun hist s a => if a = f hist s then 1 else 0, fun hist s => ⟨fun a => ?_, by simp⟩,
    fun hist s a ha => ?_⟩
  · dsimp only
    split_ifs <;> norm_num
  · have ha' : a = f hist s := by
      by_contra h0
      exact ha (by simp [h0])
    subst ha'
    exact ⟨_, _, (Hmix_spec hP hσ0 hσ1 r u V (debt τ u hist)).isSol isAgg_opt, hf hist s⟩

end Potential

/-! ## Hai chiều ghép lại -/

/-- **Định lý 10 (kết quả chính).** Trong lớp mọi chính sách, kể cả có nhớ, `ρ⋆` đúng là cận trên
đúng của phần thưởng dài hạn xấu nhất khi phải giữ ràng buộc `J_u(π) ≥ τ`. Giả thiết duy nhất ngoài
`r, u ∈ [0,1]` và `σ ∈ (0,1]` là bài toán khả thi: `g⋆_u ≥ τ`. -/
theorem isLUB_rhoStar (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) {r u : S → A → ℝ}
    (hr : ∀ s a, 0 ≤ r s a ∧ r s a ≤ 1) (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) {τ : ℝ}
    (hτ : τ ≤ gstar P σ u) : IsLUB (feasibleValues P σ r u τ) (rhoStar P σ r u τ) := by
  constructor
  · rintro _ ⟨π, hπ, hu', rfl⟩
    exact theorem10a_rhoStar hP hσ0 hσ1 hπ hu'
  · intro b hb
    refine le_of_forall_pos_le_add fun ε hε => ?_
    have hK : 0 < 1 / 2 + 1 / σ := by positivity
    have hV : 0 < (1 / 2 + 1 / σ) / ε := div_pos hK hε
    obtain ⟨π, hπ⟩ := exists_debtPolicy hP hσ0 hσ1 r u ((1 / 2 + 1 / σ) / ε) τ
    have h1 := theorem10b_reward_rhoStar hP hσ0 hσ1 hr hu hV hτ hπ
    have h2 := hb ⟨π, hπ.isPolicy, theorem10b_constraint hP hσ0 hσ1 hr hu hV hτ hπ, rfl⟩
    have h3 : 1 / ((1 / 2 + 1 / σ) / ε) * (1 / 2 + 1 / σ) = ε := by
      field_simp
    rw [h3] at h1
    linarith

/-- **Định lý 10(a).** `OPT_{Π_H}(τ) = ρ⋆`. -/
theorem OPT_eq_rhoStar (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) {r u : S → A → ℝ}
    (hr : ∀ s a, 0 ≤ r s a ∧ r s a ≤ 1) (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) {τ : ℝ}
    (hτ : τ ≤ gstar P σ u) : OPT P σ r u τ = rhoStar P σ r u τ :=
  (isLUB_rhoStar hP hσ0 hσ1 hr hu hτ).sSup_eq

end RCAMDP
