import RCAMDP.Theorem10
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Mệnh đề 11(a) (lưới an toàn; mục 6.7, Phụ lục A.7)

`w` là chính sách dừng dự phòng. Chính sách `π` chơi `w` mỗi khi nợ từ `B` trở lên, còn khi nợ dưới
`B` thì chơi thế nào cũng được.

* `prop11a`: nếu `g_u^w ≥ τ` thì `J_u(π) ≥ τ`.
* `prop11a_debt_le`: nếu `g_u^w ≥ τ + κ` với `κ > 0` thì nợ kỳ vọng bị chặn đều theo thời gian, nên
  mức hụt trung bình sau `T` bước chỉ cỡ `1/T` (`prop11a_shortfall`).
-/

set_option linter.unusedSectionVars false

open Filter Topology

namespace RCAMDP

variable {S A : Type*} [Fintype S] [Fintype A] [Nonempty S] [Nonempty A]
variable {P : S → A → S → ℝ} {σ : ℝ}

/-- Lặp một bất đẳng thức một bước dạng `𝔼_t f_{t+1} ≤ q f_t + K`. -/
theorem expect_le_of_step {π : Policy S A} {Q : Adversary S A} (hπ : IsPolicy π)
    (hQ : IsAdversary P σ Q) {f : Hist S A → S → ℝ} {q K : ℝ} (hq : 0 ≤ q)
    (hstep : ∀ hist s, ∑ a, π hist s a * ∑ t, Q hist s a t * f (hist ++ [(s, a)]) t ≤
      q * f hist s + K) (n : ℕ) (hist : Hist S A) (s : S) :
    expect π Q f n hist s ≤ q ^ n * f hist s + K * ∑ k ∈ Finset.range n, q ^ k := by
  induction n generalizing hist s with
  | zero => simp [expect]
  | succ n ih =>
    obtain ⟨G, hG⟩ : ∃ G, G = K * ∑ k ∈ Finset.range n, q ^ k := ⟨_, rfl⟩
    rw [← hG] at ih
    have h1 : ∀ a, ∑ t, Q hist s a t * expect π Q f n (hist ++ [(s, a)]) t ≤
        q ^ n * (∑ t, Q hist s a t * f (hist ++ [(s, a)]) t) + G := fun a => by
      refine (sum_le_sum_of_weight (hQ hist s a).1 fun t => ih (hist ++ [(s, a)]) t).trans_eq ?_
      rw [sum_add_const (hQ hist s a).2.1, sum_const_mul]
    have h2 := sum_le_sum_of_weight (hπ hist s).1 h1
    rw [sum_add_const (hπ hist s).2, sum_const_mul] at h2
    have h3 := mul_le_mul_of_nonneg_left (hstep hist s) (pow_nonneg hq n)
    simp only [expect]
    rw [Finset.sum_range_succ, mul_add, ← hG, pow_succ]
    linarith

section Safe
variable {u w : S → A → ℝ} {τ B κ : ℝ}

/-- Bias của chính sách dự phòng, chuẩn hóa `0 ≤ h ≤ 1/σ`. -/
theorem exists_safe_bias (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hw : IsStationary w) :
    ∃ h : S → ℝ, (∀ s, 0 ≤ h s ∧ h s ≤ 1 / σ) ∧ IsSolPi P σ u w (gainPi P σ u w) h := by
  have hm := isAgg_of_stationary hw
  obtain ⟨H, hH⟩ := exists_fix hP hσ0 hσ1 hm u
  have hs : IsSolPi P σ u w (σ * ⨅ t, H t) H := hH.isSol hm
  refine ⟨H, fun s => ⟨hH.nonneg hP hσ0 hσ1 hm (fun s a => (hu s a).1) s,
    hH.le_div hP hσ0 hσ1 hm (fun s a => (hu s a).2) s⟩, ?_⟩
  rw [gainPi_eq hP hσ0 hσ1 hw hs]
  exact hs

/-- Khi nợ từ 1 trở lên thì bước sau không bị cắt ở 0. -/
theorem debt_append_of_one_le (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) {hist : Hist S A}
    (h1 : 1 ≤ debt τ u hist) (s : S) (a : A) :
    0 ≤ τ ∧ debt τ u (hist ++ [(s, a)]) = debt τ u hist + τ - u s a := by
  rcases le_total τ 0 with h0 | h0
  · rw [debt_eq_zero h0 (fun s a => (hu s a).1)] at h1
    norm_num at h1
  · refine ⟨h0, ?_⟩
    rw [debt_append]
    exact max_eq_right (by linarith [(hu s a).2])

/-- `Z_t = Y_t - h(s_t) + 1/σ`. -/
noncomputable def Zpot (σ τ : ℝ) (u : S → A → ℝ) (h : S → ℝ) (hist : Hist S A) (s : S) : ℝ :=
  debt τ u hist - h s + 1 / σ

/-- Bước ở chế độ trả nợ (`Y_t ≥ B ≥ 1`): `|Z_{t+1} - Z_t| ≤ D = 1 + 1/σ` và
`𝔼_t[Z_{t+1} - Z_t] ≤ -κ`. Viết gộp cho mọi hàm `φ` bị chặn trên bởi một hàm affine của bước nhảy. -/
theorem safe_step (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hτ1 : τ ≤ 1) (hB : 1 ≤ B)
    (hg : τ + κ ≤ gainPi P σ u w) {h : S → ℝ} (hh : ∀ s, 0 ≤ h s ∧ h s ≤ 1 / σ)
    (hs : IsSolPi P σ u w (gainPi P σ u w) h) {π : Policy S A} (hπ : IsPolicy π)
    (hsafe : ∀ hist s, B ≤ debt τ u hist → π hist s = w s) {Q : Adversary S A}
    (hQ : IsAdversary P σ Q) {hist : Hist S A} {s : S} (hY : B ≤ debt τ u hist)
    {φ : ℝ → ℝ} {α β : ℝ} (hβ : 0 ≤ β)
    (hφ : ∀ x, |x| ≤ 1 + 1 / σ → φ (Zpot σ τ u h hist s + x) ≤ α + β * x) :
    ∑ a, π hist s a * ∑ t, Q hist s a t * φ (Zpot σ τ u h (hist ++ [(s, a)]) t) ≤ α - β * κ := by
  have h1 : 1 ≤ debt τ u hist := hB.trans hY
  have hw : π hist s = w s := hsafe hist s hY
  have h2 : ∀ a, ∑ t, Q hist s a t * φ (Zpot σ τ u h (hist ++ [(s, a)]) t) ≤
      (-β) * (u s a + ∑ t, Q hist s a t * h t) + (α + β * (τ + h s)) := fun a => by
    obtain ⟨h0, h3⟩ := debt_append_of_one_le hu h1 s a
    have h4 : ∀ t, φ (Zpot σ τ u h (hist ++ [(s, a)]) t) ≤
        (-β) * h t + (α + β * (τ - u s a + h s)) := fun t => by
      have h5 : Zpot σ τ u h (hist ++ [(s, a)]) t =
          Zpot σ τ u h hist s + (τ - u s a + (h s - h t)) := by
        unfold Zpot; rw [h3]; ring
      rw [h5]
      refine (hφ _ ?_).trans_eq (by ring)
      rw [abs_le]
      have h6 := hu s a
      have h7 := hh s
      have h8 := hh t
      constructor <;> linarith
    refine (sum_le_sum_of_weight (hQ hist s a).1 h4).trans_eq ?_
    rw [sum_add_const (hQ hist s a).2.1, sum_const_mul]
    ring
  refine (sum_le_sum_of_weight (hπ hist s).1 h2).trans ?_
  rw [sum_add_const (hπ hist s).2, sum_const_mul, hw]
  have h9 : gainPi P σ u w + h s ≤ ∑ a, w s a * (u s a + ∑ t, Q hist s a t * h t) := by
    rw [hs s]
    refine sum_le_sum_of_weight (fun a => ?_) fun a => ?_
    · have := (hπ hist s).1 a
      rwa [hw] at this
    · linarith [worst_le (hQ hist s a) h]
  have h10 := mul_le_mul_of_nonneg_left h9 hβ
  have h11 := mul_le_mul_of_nonneg_left hg hβ
  linarith

/-- Bước ở chế độ tự do (`Y_t < B`): `0 ≤ Z_{t+1} ≤ B + D`, dù chính sách chơi gì. -/
theorem free_step (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hτ1 : τ ≤ 1)
    {h : S → ℝ} (hh : ∀ s, 0 ≤ h s ∧ h s ≤ 1 / σ) {hist : Hist S A} (hY : debt τ u hist < B)
    (s : S) (a : A) (t : S) :
    0 ≤ Zpot σ τ u h (hist ++ [(s, a)]) t ∧
      Zpot σ τ u h (hist ++ [(s, a)]) t ≤ B + (1 + 1 / σ) := by
  have h1 := (abs_le.mp (debt_diff hτ1 hu hist s a)).2
  have h2 := debt_nonneg (τ := τ) (u := u) (hist ++ [(s, a)])
  have h3 := hh t
  unfold Zpot
  constructor <;> linarith

theorem debt_le_Zpot {h : S → ℝ} (hh : ∀ s, 0 ≤ h s ∧ h s ≤ 1 / σ) (hist : Hist S A) (s : S) :
    debt τ u hist ≤ Zpot σ τ u h hist s := by
  unfold Zpot
  linarith [(hh s).2]

/-! ## Trường hợp κ = 0 -/

/-- **Mệnh đề 11(a), κ = 0, hữu hạn bước.** Sau `n` bước, trước mọi đối thủ:
`𝔼 Y_n ≤ √(n (B + 1 + 1/σ)² + 1/σ²)`. -/
theorem prop11a_debt_sqrt (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hB : 1 ≤ B) (hw : IsStationary w)
    (hg : τ ≤ gainPi P σ u w) {π : Policy S A} (hπ : IsPolicy π)
    (hsafe : ∀ hist s, B ≤ debt τ u hist → π hist s = w s) {Q : Adversary S A}
    (hQ : IsAdversary P σ Q) (n : ℕ) (s : S) :
    expect π Q (fun hist _ => debt τ u hist) n [] s ≤
      √(n * (B + (1 + 1 / σ)) ^ 2 + (1 / σ) ^ 2) := by
  obtain ⟨h, hh, hs⟩ := exists_safe_bias hP hσ0 hσ1 hu hw
  have hτ1 : τ ≤ 1 := by
    have h1 := J_le_gstar hP hσ0 hσ1 u (isPolicy_stat hw)
    rw [J_stat hP hσ0 hσ1 hw] at h1
    exact (hg.trans h1).trans (gstar_le hP hσ0 hσ1 fun s a => (hu s a).2)
  have hσ' : 0 < 1 / σ := by positivity
  have hstep : ∀ hist s, ∑ a, π hist s a * ∑ t, Q hist s a t *
      (Zpot σ τ u h (hist ++ [(s, a)]) t) ^ 2 ≤
        1 * (Zpot σ τ u h hist s) ^ 2 + (B + (1 + 1 / σ)) ^ 2 := by
    intro hist s
    rcases le_or_gt B (debt τ u hist) with hY | hY
    · have hZ : 0 ≤ Zpot σ τ u h hist s := (debt_nonneg hist).trans (debt_le_Zpot hh hist s)
      have h1 := safe_step hu hτ1 hB (κ := 0) (by simpa using hg) hh hs hπ hsafe hQ
        (s := s) hY (φ := fun x => x ^ 2)
        (α := (Zpot σ τ u h hist s) ^ 2 + (1 + 1 / σ) ^ 2)
        (β := 2 * Zpot σ τ u h hist s) (by linarith) fun x hx => by
          have h2 : x ^ 2 ≤ (1 + 1 / σ) ^ 2 := by
            rw [← sq_abs x]
            exact pow_le_pow_left₀ (abs_nonneg x) hx 2
          nlinarith
      have h3 : (1 + 1 / σ) ^ 2 ≤ (B + (1 + 1 / σ)) ^ 2 :=
        pow_le_pow_left₀ (by linarith) (by linarith) 2
      simp only [mul_zero, sub_zero] at h1
      linarith
    · have h1 : ∑ a, π hist s a * ∑ t, Q hist s a t *
          (Zpot σ τ u h (hist ++ [(s, a)]) t) ^ 2 ≤ (B + (1 + 1 / σ)) ^ 2 :=
        avg_le (hπ hist s) fun a _ => avg_le (ball_isProb (hQ hist s a)) fun t _ => by
          have h2 := free_step hu hτ1 hh hY s a t
          exact pow_le_pow_left₀ h2.1 h2.2 2
      linarith [sq_nonneg (Zpot σ τ u h hist s)]
  have h1 := expect_le_of_step hπ hQ (f := fun hist s => (Zpot σ τ u h hist s) ^ 2) zero_le_one
    hstep n [] s
  simp only [one_pow, one_mul, Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_one] at h1
  have h2 := expect_mono hπ hQ (f := fun hist _ => debt τ u hist ^ 2)
    (g := fun hist s => (Zpot σ τ u h hist s) ^ 2)
    (fun hist s => pow_le_pow_left₀ (debt_nonneg hist) (debt_le_Zpot hh hist s) 2) n [] s
  have h3 := sq_expect_le hπ hQ (fun hist _ => debt τ u hist) n [] s
  have h4 : (Zpot σ τ u h ([] : Hist S A) s) ^ 2 ≤ (1 / σ) ^ 2 := by
    have h5 := hh s
    unfold Zpot
    rw [debt_nil]
    exact pow_le_pow_left₀ (by linarith) (by linarith) 2
  refine Real.le_sqrt_of_sq_le ?_
  linarith

/-- **Mệnh đề 11(a), κ = 0.** Nếu `g_u^w ≥ τ` và `B ≥ 1` thì mọi chính sách chơi `w` khi nợ từ `B`
trở lên (còn lại tùy ý) đều có `J_u ≥ τ`. -/
theorem prop11a (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hB : 1 ≤ B) (hw : IsStationary w)
    (hg : τ ≤ gainPi P σ u w) {π : Policy S A} (hπ : IsPolicy π)
    (hsafe : ∀ hist s, B ≤ debt τ u hist → π hist s = w s) : τ ≤ J P σ u π :=
  le_J hP hσ0.le hπ (d := √((1 / σ) ^ 2)) (e := √((B + (1 + 1 / σ)) ^ 2)) fun Q hQ n s => by
    have h1 := constraint_le_expect_debt hπ hQ τ u n s
    have h2 := prop11a_debt_sqrt hP hσ0 hσ1 hu hB hw hg hπ hsafe hQ n s
    have h3 := sqrt_lin_le (a := (B + (1 + 1 / σ)) ^ 2) (b := (1 / σ) ^ 2)
      (sq_nonneg _) (sq_nonneg _) n
    linarith

/-! ## Trường hợp κ > 0 -/

/-- `eˣ ≤ 1 + x + 0,72 x²` khi `|x| ≤ 1`. -/
theorem exp_le_quad {x : ℝ} (hx : |x| ≤ 1) : Real.exp x ≤ 1 + x + 0.72 * x ^ 2 := by
  have h1 := (abs_le.mp (Real.exp_bound hx (n := 4) (by norm_num))).2
  have h2 : |x| ^ 4 = x ^ 2 * x ^ 2 := by
    rw [show |x| ^ 4 = (|x| ^ 2) ^ 2 by ring, sq_abs]; ring
  have h3 : x ^ 2 ≤ 1 := (sq_le_one_iff_abs_le_one x).mpr hx
  have h4 := abs_le.mp hx
  have h5 : x ^ 3 ≤ x ^ 2 := by nlinarith [sq_nonneg x]
  have h6 : x ^ 2 * x ^ 2 ≤ x ^ 2 := by nlinarith [sq_nonneg x]
  rw [h2] at h1
  norm_num [Finset.sum_range_succ, Nat.factorial] at h1
  nlinarith [sq_nonneg x]

/-- **Mệnh đề 11(a), κ > 0 (công thức cuối phần (a) của A.7).** Nếu `g_u^w ≥ τ + κ` thì với mọi `t`
và mọi đối thủ, đặt `D = 1 + 1/σ`: `𝔼 Y_t ≤ B + D + (D²/κ) ln(1 + 3,6 D²/κ²)`. -/
theorem prop11a_debt_le (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hB : 1 ≤ B) (hw : IsStationary w) (hκ : 0 < κ)
    (hg : τ + κ ≤ gainPi P σ u w) {π : Policy S A} (hπ : IsPolicy π)
    (hsafe : ∀ hist s, B ≤ debt τ u hist → π hist s = w s) {Q : Adversary S A}
    (hQ : IsAdversary P σ Q) (n : ℕ) (s : S) :
    expect π Q (fun hist _ => debt τ u hist) n [] s ≤
      B + (1 + 1 / σ) +
        (1 + 1 / σ) ^ 2 / κ * Real.log (1 + 3.6 * (1 + 1 / σ) ^ 2 / κ ^ 2) := by
  obtain ⟨h, hh, hs⟩ := exists_safe_bias hP hσ0 hσ1 hu hw
  have hg1 : gainPi P σ u w ≤ 1 := by
    have h1 := J_le_gstar hP hσ0 hσ1 u (isPolicy_stat hw)
    rw [J_stat hP hσ0 hσ1 hw] at h1
    exact h1.trans (gstar_le hP hσ0 hσ1 fun s a => (hu s a).2)
  have hτ1 : τ ≤ 1 := by linarith
  have hσ' : 1 ≤ 1 / σ := by rw [le_div_iff₀ hσ0]; linarith
  obtain ⟨D, hD⟩ : ∃ D, D = 1 + 1 / σ := ⟨_, rfl⟩
  have hD2 : 2 ≤ D := by linarith
  have hD0 : 0 < D := by linarith
  rw [← hD]
  have hM1 : 1 ≤ 1 + 3.6 * D ^ 2 / κ ^ 2 := by
    have : 0 ≤ 3.6 * D ^ 2 / κ ^ 2 := by positivity
    linarith
  have hlog : 0 ≤ Real.log (1 + 3.6 * D ^ 2 / κ ^ 2) := Real.log_nonneg hM1
  -- Khi `τ ≤ 0` thì nợ luôn bằng 0.
  rcases le_total τ 0 with hτ0 | hτ0
  · have h1 : (fun (hist : Hist S A) (_ : S) => debt τ u hist) = fun _ _ => 0 := by
      ext hist _
      exact debt_eq_zero hτ0 (fun s a => (hu s a).1) hist
    rw [h1, expect_const hπ hQ]
    positivity
  have hκ1 : κ ≤ 1 := by linarith
  -- Các hằng số của chứng minh.
  obtain ⟨η, hη⟩ : ∃ η, η = κ / D ^ 2 := ⟨_, rfl⟩
  have hη0 : 0 < η := hη ▸ by positivity
  have hηD : η * D ≤ 1 / 2 := by
    have h1 : η * D = κ / D := by rw [hη]; field_simp
    rw [h1, div_le_iff₀ hD0]
    linarith
  have hηD2 : η * D ^ 2 = κ := by rw [hη]; field_simp
  obtain ⟨θ, hθ⟩ : ∃ θ, θ = 0.28 * (η * κ) := ⟨_, rfl⟩
  have hθ0 : 0 < θ := hθ ▸ by positivity
  have hθ1 : θ ≤ 1 := by
    have h1 : η ≤ 1 / 4 := by nlinarith
    have h2 : η * κ ≤ 1 / 4 * 1 := mul_le_mul h1 hκ1 hκ.le (by norm_num)
    rw [hθ]
    linarith
  have hstep : ∀ hist s, ∑ a, π hist s a * ∑ t, Q hist s a t *
      Real.exp (η * Zpot σ τ u h (hist ++ [(s, a)]) t) ≤
        (1 - θ) * Real.exp (η * Zpot σ τ u h hist s) + Real.exp (η * (B + D)) := by
    intro hist s
    rcases le_or_gt B (debt τ u hist) with hY | hY
    · have hE := Real.exp_pos (η * Zpot σ τ u h hist s)
      have h1 := safe_step hu hτ1 hB (κ := κ) hg hh hs hπ hsafe hQ
        (s := s) hY (φ := fun x => Real.exp (η * x))
        (α := Real.exp (η * Zpot σ τ u h hist s) * (1 + 0.72 * (η * κ)))
        (β := Real.exp (η * Zpot σ τ u h hist s) * η) (by positivity) fun x hx => by
          rw [← hD] at hx
          have h2 : |η * x| ≤ 1 := by
            rw [abs_mul, abs_of_pos hη0]
            exact (mul_le_mul_of_nonneg_left hx hη0.le).trans (by linarith)
          have h3 : x ^ 2 ≤ D ^ 2 := by
            rw [← sq_abs x]
            exact pow_le_pow_left₀ (abs_nonneg x) hx 2
          have h4 : (η * x) ^ 2 ≤ η * κ := by
            calc (η * x) ^ 2 = η ^ 2 * x ^ 2 := by ring
              _ ≤ η ^ 2 * D ^ 2 := mul_le_mul_of_nonneg_left h3 (by positivity)
              _ = η * κ := by rw [← hηD2]; ring
          have h5 : Real.exp (η * x) ≤ 1 + 0.72 * (η * κ) + η * x := by
            linarith [exp_le_quad h2]
          rw [mul_add, Real.exp_add]
          calc Real.exp (η * Zpot σ τ u h hist s) * Real.exp (η * x)
              ≤ Real.exp (η * Zpot σ τ u h hist s) * (1 + 0.72 * (η * κ) + η * x) :=
                mul_le_mul_of_nonneg_left h5 hE.le
            _ = _ := by ring
      have h6 : Real.exp (η * Zpot σ τ u h hist s) * (1 + 0.72 * (η * κ)) -
          Real.exp (η * Zpot σ τ u h hist s) * η * κ =
          (1 - θ) * Real.exp (η * Zpot σ τ u h hist s) := by
        rw [hθ]; ring
      rw [h6] at h1
      linarith [Real.exp_pos (η * (B + D))]
    · have h1 : ∑ a, π hist s a * ∑ t, Q hist s a t *
          Real.exp (η * Zpot σ τ u h (hist ++ [(s, a)]) t) ≤ Real.exp (η * (B + D)) :=
        avg_le (hπ hist s) fun a _ => avg_le (ball_isProb (hQ hist s a)) fun t _ => by
          have h2 := (free_step hu hτ1 hh hY s a t).2
          rw [← hD] at h2
          exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left h2 hη0.le)
      have h3 : 0 ≤ (1 - θ) * Real.exp (η * Zpot σ τ u h hist s) :=
        mul_nonneg (by linarith) (Real.exp_pos _).le
      linarith
  have h1 := expect_le_of_step hπ hQ
    (f := fun hist s => Real.exp (η * Zpot σ τ u h hist s)) (by linarith) hstep n [] s
  -- Tổng cấp số nhân không quá `1/θ`.
  have h2 : ∑ k ∈ Finset.range n, (1 - θ) ^ k ≤ 1 / θ := by
    have h3 := mul_neg_geom_sum (1 - θ) n
    have h4 : 0 ≤ (1 - θ) ^ n := pow_nonneg (by linarith) n
    rw [le_div_iff₀ hθ0]
    have h5 : 1 - (1 - θ) = θ := by ring
    rw [h5] at h3
    linarith
  have hE := Real.exp_pos (η * (B + D))
  have h3 : (1 - θ) ^ n * Real.exp (η * Zpot σ τ u h ([] : Hist S A) s) ≤
      Real.exp (η * (B + D)) := by
    have h4 : Real.exp (η * Zpot σ τ u h ([] : Hist S A) s) ≤ Real.exp (η * (B + D)) := by
      refine Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left ?_ hη0.le)
      unfold Zpot
      rw [debt_nil]
      linarith [(hh s).1]
    have h5 : (1 - θ) ^ n ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
    calc (1 - θ) ^ n * Real.exp (η * Zpot σ τ u h ([] : Hist S A) s)
        ≤ 1 * Real.exp (η * Zpot σ τ u h ([] : Hist S A) s) :=
          mul_le_mul_of_nonneg_right h5 (Real.exp_pos _).le
      _ ≤ Real.exp (η * (B + D)) := by rwa [one_mul]
  have h4 : 1 / θ ≤ 3.6 * D ^ 2 / κ ^ 2 := by
    have h5 : θ = 0.28 * κ ^ 2 / D ^ 2 := by rw [hθ, hη]; ring
    rw [h5, div_le_div_iff₀ (by positivity) (by positivity)]
    have h6 : 3.6 * D ^ 2 * (0.28 * κ ^ 2 / D ^ 2) = 3.6 * 0.28 * κ ^ 2 := by field_simp
    rw [h6]
    nlinarith [sq_nonneg κ]
  obtain ⟨M, hM⟩ : ∃ M, M = Real.exp (η * (B + D)) * (1 + 3.6 * D ^ 2 / κ ^ 2) := ⟨_, rfl⟩
  have hM0 : 0 < M := hM ▸ by positivity
  have h5 : expect π Q (fun hist s => Real.exp (η * Zpot σ τ u h hist s)) n [] s ≤ M := by
    have h6 := mul_le_mul_of_nonneg_left (h2.trans h4) hE.le
    rw [hM, mul_add, mul_one]
    linarith
  -- Bất đẳng thức Jensen cho hàm mũ, viết dưới dạng tiếp tuyến.
  have h6 := expect_mono hπ hQ (f := fun hist _ => debt τ u hist)
    (g := fun hist s => 1 / (η * M) * Real.exp (η * Zpot σ τ u h hist s) +
      0 * Real.exp (η * Zpot σ τ u h hist s) + (Real.log M - 1) / η)
    (fun hist s => by
      have h7 := Real.add_one_le_exp (η * Zpot σ τ u h hist s - Real.log M)
      rw [Real.exp_sub, Real.exp_log hM0] at h7
      have h8 := debt_le_Zpot (τ := τ) (u := u) hh hist s
      have h9 : 1 / (η * M) * Real.exp (η * Zpot σ τ u h hist s) +
          0 * Real.exp (η * Zpot σ τ u h hist s) + (Real.log M - 1) / η =
          (Real.exp (η * Zpot σ τ u h hist s) / M + Real.log M - 1) / η := by
        field_simp
        ring
      rw [h9]
      refine h8.trans ?_
      rw [le_div_iff₀ hη0]
      linarith) n [] s
  rw [expect_lin hπ hQ (1 / (η * M)) 0 ((Real.log M - 1) / η)
    (fun hist s => Real.exp (η * Zpot σ τ u h hist s))
    (fun hist s => Real.exp (η * Zpot σ τ u h hist s))] at h6
  have h7 : 1 / (η * M) * expect π Q (fun hist s => Real.exp (η * Zpot σ τ u h hist s)) n [] s ≤
      1 / (η * M) * M := mul_le_mul_of_nonneg_left h5 (by positivity)
  have h8 : 1 / (η * M) * M = 1 / η := by field_simp
  have h9 : Real.log M / η =
      B + D + D ^ 2 / κ * Real.log (1 + 3.6 * D ^ 2 / κ ^ 2) := by
    rw [hM, Real.log_mul (Real.exp_pos _).ne' (by linarith), Real.log_exp]
    have h10 : D ^ 2 / κ = 1 / η := by rw [hη]; field_simp
    rw [h10]
    field_simp
  have h10 : (Real.log M - 1) / η = Real.log M / η - 1 / η := by ring
  rw [h10, h9] at h6
  linarith

/-- **Mệnh đề 11(a), κ > 0: mức hụt trung bình cỡ `1/T`.** Tổng phần hụt kỳ vọng so với `n τ` không
quá một hằng số không phụ thuộc `n`. -/
theorem prop11a_shortfall (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hB : 1 ≤ B) (hw : IsStationary w) (hκ : 0 < κ)
    (hg : τ + κ ≤ gainPi P σ u w) {π : Policy S A} (hπ : IsPolicy π)
    (hsafe : ∀ hist s, B ≤ debt τ u hist → π hist s = w s) {Q : Adversary S A}
    (hQ : IsAdversary P σ Q) (n : ℕ) (s : S) :
    n * τ - total u π Q n [] s ≤ B + (1 + 1 / σ) +
      (1 + 1 / σ) ^ 2 / κ * Real.log (1 + 3.6 * (1 + 1 / σ) ^ 2 / κ ^ 2) :=
  (constraint_le_expect_debt hπ hQ τ u n s).trans
    (prop11a_debt_le hP hσ0 hσ1 hu hB hw hκ hg hπ hsafe hQ n s)

end Safe

end RCAMDP
