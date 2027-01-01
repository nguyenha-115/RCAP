import RCAMDP.Bellman
import Mathlib.Topology.Algebra.Order.LiminfLimsup
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecificLimits.Basic

/-!
# Tổng kỳ vọng, giá trị dài hạn, quy hoạch động bền vững (mục 4)

* Tính chất cơ bản của `total` và `expect`: tuyến tính, đơn điệu, và bất đẳng thức cộng dồn
  `total_add_expect_le` (dạng hữu hạn của lập luận siêu martingale).
* `J` là `min` theo trạng thái đầu của `J_c(π; s)`.
* Cực tiểu theo mọi đối thủ có nhớ tính được bằng quy hoạch động bền vững, và đạt được bởi một
  đối thủ.
-/

set_option linter.unusedSectionVars false

open Filter Topology

namespace RCAMDP

variable {S A : Type*} [Fintype S] [Fintype A]

/-! ## Trung bình có trọng số -/

theorem avg_le {X : Type*} [Fintype X] {w : X → ℝ} (hw : IsProb w) {x : X → ℝ} {M : ℝ}
    (h : ∀ a, w a ≠ 0 → x a ≤ M) : ∑ a, w a * x a ≤ M := by
  calc ∑ a, w a * x a ≤ ∑ a, w a * M := by
        refine Finset.sum_le_sum fun a _ => ?_
        rcases eq_or_ne (w a) 0 with h0 | h0
        · simp [h0]
        · exact mul_le_mul_of_nonneg_left (h a h0) (hw.1 a)
    _ = M := by rw [← Finset.sum_mul, hw.2, one_mul]

theorem sum_lin {X : Type*} [Fintype X] {q : X → ℝ} (hq : ∑ t, q t = 1) (x y z : ℝ)
    (f g : X → ℝ) :
    ∑ t, q t * (x * f t + y * g t + z) = x * ∑ t, q t * f t + y * ∑ t, q t * g t + z := by
  rw [sum_add_const hq]
  congr 1
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun t _ => by ring

section Total
variable {P : S → A → S → ℝ} {σ : ℝ} {π : Policy S A} {Q : Adversary S A}

theorem ball_isProb {p q : S → ℝ} (hq : q ∈ Ball σ p) : IsProb q := ⟨hq.1, hq.2.1⟩

theorem total_lin (hπ : IsPolicy π) (hQ : IsAdversary P σ Q) (x y z : ℝ) (c c' : S → A → ℝ)
    (n : ℕ) (hist : Hist S A) (s : S) :
    total (fun s a => x * c s a + y * c' s a + z) π Q n hist s =
      x * total c π Q n hist s + y * total c' π Q n hist s + n * z := by
  induction n generalizing hist s with
  | zero => simp [total]
  | succ n ih =>
    simp only [total]
    have h1 : ∀ a, (x * c s a + y * c' s a + z) + ∑ t, Q hist s a t *
          total (fun s a => x * c s a + y * c' s a + z) π Q n (hist ++ [(s, a)]) t
        = x * (c s a + ∑ t, Q hist s a t * total c π Q n (hist ++ [(s, a)]) t)
          + y * (c' s a + ∑ t, Q hist s a t * total c' π Q n (hist ++ [(s, a)]) t)
          + (z + n * z) := by
      intro a
      simp only [ih]
      rw [sum_lin (hQ hist s a).2.1]
      ring
    simp only [h1]
    rw [sum_lin (hπ hist s).2]
    push_cast
    ring

theorem expect_lin (hπ : IsPolicy π) (hQ : IsAdversary P σ Q) (x y z : ℝ)
    (f g : Hist S A → S → ℝ) (n : ℕ) (hist : Hist S A) (s : S) :
    expect π Q (fun hist s => x * f hist s + y * g hist s + z) n hist s =
      x * expect π Q f n hist s + y * expect π Q g n hist s + z := by
  induction n generalizing hist s with
  | zero => simp [expect]
  | succ n ih =>
    simp only [expect, ih]
    have h1 : ∀ a, ∑ t, Q hist s a t * (x * expect π Q f n (hist ++ [(s, a)]) t
          + y * expect π Q g n (hist ++ [(s, a)]) t + z)
        = x * ∑ t, Q hist s a t * expect π Q f n (hist ++ [(s, a)]) t
          + y * ∑ t, Q hist s a t * expect π Q g n (hist ++ [(s, a)]) t + z :=
      fun a => sum_lin (hQ hist s a).2.1 _ _ _ _ _
    simp only [h1]
    exact sum_lin (hπ hist s).2 _ _ _ _ _

theorem expect_mono (hπ : IsPolicy π) (hQ : IsAdversary P σ Q) {f g : Hist S A → S → ℝ}
    (hfg : ∀ hist s, f hist s ≤ g hist s) (n : ℕ) (hist : Hist S A) (s : S) :
    expect π Q f n hist s ≤ expect π Q g n hist s := by
  induction n generalizing hist s with
  | zero => exact hfg hist s
  | succ n ih =>
    simp only [expect]
    exact sum_le_sum_of_weight (hπ hist s).1 fun a =>
      sum_le_sum_of_weight (hQ hist s a).1 fun t => ih _ _

theorem expect_const (hπ : IsPolicy π) (hQ : IsAdversary P σ Q) (k : ℝ) (n : ℕ)
    (hist : Hist S A) (s : S) : expect π Q (fun _ _ => k) n hist s = k := by
  have := expect_lin hπ hQ 0 0 k (fun _ _ => 0) (fun _ _ => 0) n hist s
  simpa using this

/-- `total` đúng là tổng theo thời gian của kỳ vọng phần thưởng từng bước. -/
theorem total_eq_sum_expect (π : Policy S A) (Q : Adversary S A) (c : S → A → ℝ) (n : ℕ)
    (hist : Hist S A) (s : S) :
    total c π Q n hist s =
      ∑ k ∈ Finset.range n, expect π Q (fun hist s => ∑ a, π hist s a * c s a) k hist s := by
  induction n generalizing hist s with
  | zero => simp [total]
  | succ n ih =>
    rw [Finset.sum_range_succ']
    simp only [total, expect, ih]
    simp only [mul_add, Finset.sum_add_distrib]
    rw [add_comm]
    congr 1
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [← Finset.mul_sum, Finset.sum_comm]
    simp only [Finset.mul_sum]

/-- Bất đẳng thức cộng dồn: nếu mỗi bước `c + (f ở bước sau) ≤ f + K` theo kỳ vọng thì sau `n` bước
`𝔼[tổng c] + 𝔼[f cuối] ≤ f đầu + nK`. -/
theorem total_add_expect_le (hπ : IsPolicy π) (hQ : IsAdversary P σ Q) {c : S → A → ℝ}
    {f : Hist S A → S → ℝ} {K : ℝ}
    (hstep : ∀ hist s, ∑ a, π hist s a *
      (c s a + ∑ t, Q hist s a t * f (hist ++ [(s, a)]) t) ≤ f hist s + K)
    (n : ℕ) (hist : Hist S A) (s : S) :
    total c π Q n hist s + expect π Q f n hist s ≤ f hist s + n * K := by
  induction n generalizing hist s with
  | zero => simp [total, expect]
  | succ n ih =>
    have h1 : total c π Q (n + 1) hist s + expect π Q f (n + 1) hist s =
        ∑ a, π hist s a * (c s a + ∑ t, Q hist s a t *
          (total c π Q n (hist ++ [(s, a)]) t + expect π Q f n (hist ++ [(s, a)]) t)) := by
      simp only [total, expect, mul_add, Finset.sum_add_distrib, add_assoc]
    have h2 : ∀ a, c s a + ∑ t, Q hist s a t *
          (total c π Q n (hist ++ [(s, a)]) t + expect π Q f n (hist ++ [(s, a)]) t) ≤
        (c s a + ∑ t, Q hist s a t * f (hist ++ [(s, a)]) t) + n * K := by
      intro a
      have h3 := sum_le_sum_of_weight (hQ hist s a).1 fun t => ih (hist ++ [(s, a)]) t
      rw [sum_add_const (hQ hist s a).2.1] at h3
      linarith
    have h4 := sum_le_sum_of_weight (hπ hist s).1 h2
    rw [sum_add_const (hπ hist s).2] at h4
    have h5 := hstep hist s
    rw [h1]
    push_cast
    linarith

theorem total_le (hπ : IsPolicy π) (hQ : IsAdversary P σ Q) {c : S → A → ℝ} {C : ℝ}
    (hc : ∀ s a, c s a ≤ C) (n : ℕ) (hist : Hist S A) (s : S) :
    total c π Q n hist s ≤ n * C := by
  have h1 := total_add_expect_le hπ hQ (c := c) (f := fun _ _ => 0) (K := C)
    (fun hist s => by simpa using avg_le (hπ hist s) fun a _ => hc s a) n hist s
  rw [expect_const hπ hQ] at h1
  linarith

theorem abs_total_le (hπ : IsPolicy π) (hQ : IsAdversary P σ Q) {c : S → A → ℝ} {C : ℝ}
    (hc : ∀ s a, |c s a| ≤ C) (n : ℕ) (hist : Hist S A) (s : S) :
    |total c π Q n hist s| ≤ n * C := by
  have h1 := total_le hπ hQ (fun s a => (abs_le.mp (hc s a)).2) n hist s
  have h2 := total_le hπ hQ (c := fun s a => (-1) * c s a + 0 * c s a + 0) (C := C)
    (fun s a => by linarith [(abs_le.mp (hc s a)).1]) n hist s
  rw [total_lin hπ hQ] at h2
  rw [abs_le]
  constructor <;> linarith

theorem exists_abs_bound (c : S → A → ℝ) : ∃ C, 0 ≤ C ∧ ∀ s a, |c s a| ≤ C := by
  have h0 : ∀ s, 0 ≤ ∑ a, |c s a| := fun s => Finset.sum_nonneg fun _ _ => abs_nonneg _
  refine ⟨∑ s, ∑ a, |c s a|, Finset.sum_nonneg fun s _ => h0 s, fun s a => ?_⟩
  calc |c s a| ≤ ∑ a, |c s a| :=
        Finset.single_le_sum (f := fun a => |c s a|) (fun _ _ => abs_nonneg _) (Finset.mem_univ a)
    _ ≤ ∑ s, ∑ a, |c s a| :=
        Finset.single_le_sum (f := fun s => ∑ a, |c s a|) (fun s _ => h0 s) (Finset.mem_univ s)

end Total

/-! ## Cực tiểu theo đối thủ -/

section Worst
variable {P : S → A → S → ℝ} {σ : ℝ} {π : Policy S A}

/-- Đối thủ "không làm gì" luôn hợp lệ. -/
theorem isAdversary_nominal (hP : IsKernel P) (hσ0 : 0 ≤ σ) :
    IsAdversary P σ (fun _ s a => P s a) := fun _ s a => mem_ball_self hσ0 (hP s a)

theorem worstTotal_le (hπ : IsPolicy π) {Q : Adversary S A} (hQ : IsAdversary P σ Q)
    (c : S → A → ℝ) (n : ℕ) (s : S) : worstTotal P σ c π n s ≤ total c π Q n [] s := by
  obtain ⟨C, -, hC⟩ := exists_abs_bound c
  refine ciInf_le (f := fun Q : {Q : Adversary S A // IsAdversary P σ Q} => total c π Q.1 n [] s)
    ⟨-(n * C), ?_⟩ ⟨Q, hQ⟩
  rintro _ ⟨Q', rfl⟩
  exact (abs_le.mp (abs_total_le hπ Q'.2 hC n [] s)).1

theorem le_worstTotal (hP : IsKernel P) (hσ0 : 0 ≤ σ) {c : S → A → ℝ} {n : ℕ} {s : S} {x : ℝ}
    (h : ∀ Q, IsAdversary P σ Q → x ≤ total c π Q n [] s) : x ≤ worstTotal P σ c π n s := by
  have : Nonempty {Q : Adversary S A // IsAdversary P σ Q} := ⟨⟨_, isAdversary_nominal hP hσ0⟩⟩
  exact le_ciInf fun Q => h Q.1 Q.2

theorem abs_avg_le (hP : IsKernel P) (hσ0 : 0 ≤ σ) (hπ : IsPolicy π) {c : S → A → ℝ} {C : ℝ}
    (hC0 : 0 ≤ C) (hC : ∀ s a, |c s a| ≤ C) (n : ℕ) (s : S) :
    |(1 / (n : ℝ)) * worstTotal P σ c π n s| ≤ C := by
  have h1 := worstTotal_le hπ (isAdversary_nominal hP hσ0) c n s
  have h2 := (abs_le.mp (abs_total_le hπ (isAdversary_nominal hP hσ0) hC n [] s)).2
  have h3 : -(n * C) ≤ worstTotal P σ c π n s :=
    le_worstTotal hP hσ0 fun Q hQ => (abs_le.mp (abs_total_le hπ hQ hC n [] s)).1
  rcases Nat.eq_zero_or_pos n with h0 | h0
  · subst h0; simpa using hC0
  · have hn : (0 : ℝ) < n := by exact_mod_cast h0
    rw [one_div, inv_mul_eq_div, abs_le]
    constructor
    · rw [le_div_iff₀ hn]; linarith
    · rw [div_le_iff₀ hn]; linarith

variable [Nonempty S]

theorem abs_avg_inf_le (hP : IsKernel P) (hσ0 : 0 ≤ σ) (hπ : IsPolicy π) {c : S → A → ℝ} {C : ℝ}
    (hC0 : 0 ≤ C) (hC : ∀ s a, |c s a| ≤ C) (n : ℕ) :
    |(1 / (n : ℝ)) * ⨅ s, worstTotal P σ c π n s| ≤ C := by
  obtain ⟨s, hs⟩ := exists_eq_ciInf_of_finite (f := fun s => worstTotal P σ c π n s)
  rw [← hs]
  exact abs_avg_le hP hσ0 hπ hC0 hC n s

/-! ## Hai cách tính `J` -/

theorem isBoundedUnder_ge_of_abs {x : ℕ → ℝ} {C : ℝ} (h : ∀ n, |x n| ≤ C) :
    IsBoundedUnder (· ≥ ·) atTop x :=
  isBoundedUnder_of ⟨-C, fun n => (abs_le.mp (h n)).1⟩

theorem isCoboundedUnder_ge_of_abs {x : ℕ → ℝ} {C : ℝ} (h : ∀ n, |x n| ≤ C) :
    IsCoboundedUnder (· ≥ ·) atTop x :=
  IsBoundedUnder.isCoboundedUnder_ge (isBoundedUnder_of ⟨C, fun n => (abs_le.mp (h n)).2⟩)

/-- `J` đúng bằng `min_s J_c(π; s)`, đại lượng trong phát biểu bài toán ở mục 4. -/
theorem J_eq_iInf_Jat (hP : IsKernel P) (hσ0 : 0 ≤ σ) (hπ : IsPolicy π) (c : S → A → ℝ) :
    J P σ c π = ⨅ s, Jat P σ c π s := by
  obtain ⟨C, hC0, hC⟩ := exists_abs_bound c
  have hb := abs_avg_inf_le hP hσ0 hπ hC0 hC
  have hbs := fun s n => abs_avg_le hP hσ0 hπ hC0 hC n s
  apply le_antisymm
  · refine le_ciInf fun s => ?_
    exact liminf_le_liminf
      (Eventually.of_forall fun n => mul_le_mul_of_nonneg_left
        (ciInf_le' (fun s => worstTotal P σ c π n s) s) (by positivity))
      (isBoundedUnder_ge_of_abs hb) (isCoboundedUnder_ge_of_abs (hbs s))
  · refine le_of_forall_lt fun b hb1 => ?_
    obtain ⟨b', hb1', hb2'⟩ := exists_between hb1
    have h1 : ∀ s, ∀ᶠ n : ℕ in atTop, b' < (1 / (n : ℝ)) * worstTotal P σ c π n s := fun s =>
      eventually_lt_of_lt_liminf (lt_of_lt_of_le hb2' (ciInf_le' (fun s => Jat P σ c π s) s))
        (isBoundedUnder_ge_of_abs (hbs s))
    have h2 : ∀ᶠ n : ℕ in atTop, b' ≤ (1 / (n : ℝ)) * ⨅ s, worstTotal P σ c π n s := by
      filter_upwards [eventually_all.mpr h1] with n hn
      obtain ⟨s, hs⟩ := exists_eq_ciInf_of_finite (f := fun s => worstTotal P σ c π n s)
      rw [← hs]
      exact (hn s).le
    exact lt_of_lt_of_le hb1' (le_liminf_of_le (isCoboundedUnder_ge_of_abs hb) h2)

theorem tendsto_lower (a d e : ℝ) :
    Tendsto (fun n : ℕ => (1 / (n : ℝ)) * (n * a - d - e * √(n : ℝ))) atTop (𝓝 a) := by
  have h1 : Tendsto (fun n : ℕ => 1 / (n : ℝ)) atTop (𝓝 0) := tendsto_one_div_atTop_nhds_zero_nat
  have h2 : Tendsto (fun n : ℕ => 1 / √(n : ℝ)) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)
  have h3 : Tendsto (fun n : ℕ => a - d * (1 / (n : ℝ)) - e * (1 / √(n : ℝ))) atTop
      (𝓝 (a - d * 0 - e * 0)) :=
    (tendsto_const_nhds.sub (h1.const_mul d)).sub (h2.const_mul e)
  simp only [mul_zero, sub_zero] at h3
  refine h3.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hn' : (n : ℝ) ≠ 0 := by positivity
  have h4 : 1 / √(n : ℝ) = √(n : ℝ) / n := by rw [Real.sqrt_div_self, one_div]
  rw [h4]
  field_simp

/-- Cận dưới hữu hạn bước cho mọi đối thủ và mọi trạng thái đầu cho cận dưới của `J`. -/
theorem le_J (hP : IsKernel P) (hσ0 : 0 ≤ σ) (hπ : IsPolicy π) {c : S → A → ℝ} {a d e : ℝ}
    (h : ∀ Q, IsAdversary P σ Q → ∀ (n : ℕ) (s : S),
      n * a - d - e * √(n : ℝ) ≤ total c π Q n [] s) : a ≤ J P σ c π := by
  obtain ⟨C, hC0, hC⟩ := exists_abs_bound c
  have h1 : ∀ n : ℕ, (1 / (n : ℝ)) * (n * a - d - e * √(n : ℝ)) ≤
      (1 / (n : ℝ)) * ⨅ s, worstTotal P σ c π n s := fun n =>
    mul_le_mul_of_nonneg_left
      (le_ciInf fun s => le_worstTotal hP hσ0 fun Q hQ => h Q hQ n s) (by positivity)
  have h2 := tendsto_lower a d e
  rw [← h2.liminf_eq]
  exact liminf_le_liminf (Eventually.of_forall h1) h2.isBoundedUnder_ge
    (isCoboundedUnder_ge_of_abs (abs_avg_inf_le hP hσ0 hπ hC0 hC))

/-- Chỉ một đối thủ và một trạng thái đầu đã đủ cho cận trên của `J_c + l · J_{c'}`. -/
theorem J_add_mul_J_le (hP : IsKernel P) (hσ0 : 0 ≤ σ) (hπ : IsPolicy π) {c c' : S → A → ℝ}
    {l : ℝ} (hl : 0 ≤ l) {g d : ℝ} (s : S)
    (h : ∀ n : ℕ, ∃ Q, IsAdversary P σ Q ∧
      total c π Q n [] s + l * total c' π Q n [] s ≤ n * g + d) :
    J P σ c π + l * J P σ c' π ≤ g := by
  obtain ⟨C, hC0, hC⟩ := exists_abs_bound c
  obtain ⟨C', hC0', hC'⟩ := exists_abs_bound c'
  refine le_of_forall_pos_le_add fun ε hε => ?_
  have hl1 : 0 < 1 + l := by linarith
  obtain ⟨δ, hδε⟩ : ∃ δ, δ = ε / (1 + l) := ⟨_, rfl⟩
  have hδ : 0 < δ := hδε ▸ div_pos hε hl1
  have h6 : δ + l * δ = ε := by rw [hδε]; field_simp
  have e1 : ∀ᶠ n : ℕ in atTop, J P σ c π - δ < (1 / (n : ℝ)) * ⨅ s, worstTotal P σ c π n s :=
    eventually_lt_of_lt_liminf (sub_lt_self _ hδ)
      (isBoundedUnder_ge_of_abs (abs_avg_inf_le hP hσ0 hπ hC0 hC))
  have e2 : ∀ᶠ n : ℕ in atTop, J P σ c' π - δ < (1 / (n : ℝ)) * ⨅ s, worstTotal P σ c' π n s :=
    eventually_lt_of_lt_liminf (sub_lt_self _ hδ)
      (isBoundedUnder_ge_of_abs (abs_avg_inf_le hP hσ0 hπ hC0' hC'))
  have e3 : ∀ᶠ n : ℕ in atTop, J P σ c π - δ + l * (J P σ c' π - δ) ≤
      (1 / (n : ℝ)) * (n * g - (-d) - 0 * √(n : ℝ)) := by
    filter_upwards [e1, e2] with n h1 h2
    obtain ⟨Q, hQ, hQn⟩ := h n
    have h3 := (ciInf_le' (fun s => worstTotal P σ c π n s) s).trans (worstTotal_le hπ hQ c n s)
    have h4 := (ciInf_le' (fun s => worstTotal P σ c' π n s) s).trans (worstTotal_le hπ hQ c' n s)
    calc J P σ c π - δ + l * (J P σ c' π - δ)
        ≤ (1 / (n : ℝ)) * (⨅ s, worstTotal P σ c π n s)
          + l * ((1 / (n : ℝ)) * ⨅ s, worstTotal P σ c' π n s) :=
          add_le_add h1.le (mul_le_mul_of_nonneg_left h2.le hl)
      _ = (1 / (n : ℝ)) * ((⨅ s, worstTotal P σ c π n s)
          + l * ⨅ s, worstTotal P σ c' π n s) := by ring
      _ ≤ (1 / (n : ℝ)) * (n * g - (-d) - 0 * √(n : ℝ)) := by
          refine mul_le_mul_of_nonneg_left ?_ (by positivity)
          have h5 := mul_le_mul_of_nonneg_left h4 hl
          linarith
  have h5 := ge_of_tendsto (tendsto_lower g (-d) 0) e3
  linarith

end Worst

/-! ## Quy hoạch động bền vững -/

section DP
variable {P : S → A → S → ℝ} {σ : ℝ} {π : Policy S A}

/-- Giá trị `n` bước tính lùi: ở mỗi bước đối thủ chọn hàng xấu nhất cho phần còn lại. -/
noncomputable def dp (P : S → A → S → ℝ) (σ : ℝ) (c : S → A → ℝ) (π : Policy S A) :
    ℕ → Hist S A → S → ℝ
  | 0, _, _ => 0
  | n + 1, hist, s =>
      ∑ a, π hist s a * (c s a + worst σ (P s a) fun t => dp P σ c π n (hist ++ [(s, a)]) t)

theorem dp_le_total (hπ : IsPolicy π) {Q : Adversary S A} (hQ : IsAdversary P σ Q)
    (c : S → A → ℝ) (n : ℕ) (hist : Hist S A) (s : S) :
    dp P σ c π n hist s ≤ total c π Q n hist s := by
  induction n generalizing hist s with
  | zero => simp [dp, total]
  | succ n ih =>
    simp only [dp, total]
    refine sum_le_sum_of_weight (hπ hist s).1 fun a => ?_
    have h1 := worst_le (hQ hist s a) fun t => dp P σ c π n (hist ++ [(s, a)]) t
    have h2 := sum_le_sum_of_weight (hQ hist s a).1 fun t => ih (hist ++ [(s, a)]) t
    linarith

/-- Có một đối thủ đạt đúng giá trị quy hoạch động, cùng lúc với mọi trạng thái đầu. -/
theorem exists_total_eq_dp (hP : IsKernel P) (hσ0 : 0 ≤ σ) (c : S → A → ℝ) (π : Policy S A)
    (n : ℕ) : ∃ Q, IsAdversary P σ Q ∧ ∀ s, total c π Q n [] s = dp P σ c π n [] s := by
  choose q hq hqv using fun (hist : Hist S A) (s : S) (a : A) =>
    exists_worst hσ0 (hP s a) fun t => dp P σ c π (n - 1 - hist.length) (hist ++ [(s, a)]) t
  refine ⟨q, hq, ?_⟩
  have key : ∀ (k : ℕ) (hist : Hist S A) (s : S), hist.length + k = n →
      total c π q k hist s = dp P σ c π k hist s := by
    intro k
    induction k with
    | zero => intro hist s _; simp [total, dp]
    | succ k ih =>
      intro hist s hl
      simp only [total, dp]
      refine Finset.sum_congr rfl fun a _ => ?_
      have h1 : n - 1 - hist.length = k := by omega
      have h2 : ∀ t, total c π q k (hist ++ [(s, a)]) t = dp P σ c π k (hist ++ [(s, a)]) t :=
        fun t => ih _ _ (by simp only [List.length_append, List.length_cons, List.length_nil]; omega)
      simp only [h2]
      have h3 := hqv hist s a
      rw [h1] at h3
      rw [h3]
  exact fun s => key n [] s (by simp)

/-- Mục 4: nhờ cấu trúc chữ nhật, cực tiểu theo mọi đối thủ có nhớ bằng giá trị quy hoạch động bền
vững. Đúng với mọi chính sách, kể cả có nhớ. -/
theorem worstTotal_eq_dp (hP : IsKernel P) (hσ0 : 0 ≤ σ) (hπ : IsPolicy π) (c : S → A → ℝ)
    (n : ℕ) (s : S) : worstTotal P σ c π n s = dp P σ c π n [] s := by
  apply le_antisymm
  · obtain ⟨Q, hQ, hQs⟩ := exists_total_eq_dp hP hσ0 c π n
    exact (worstTotal_le hπ hQ c n s).trans_eq (hQs s)
  · exact le_worstTotal hP hσ0 fun Q hQ => dp_le_total hπ hQ c n [] s

/-- Cực tiểu trong `worstTotal` đạt được, bởi cùng một đối thủ với mọi trạng thái đầu. -/
theorem exists_worstTotal (hP : IsKernel P) (hσ0 : 0 ≤ σ) (hπ : IsPolicy π) (c : S → A → ℝ)
    (n : ℕ) : ∃ Q, IsAdversary P σ Q ∧ ∀ s, total c π Q n [] s = worstTotal P σ c π n s := by
  obtain ⟨Q, hQ, hQs⟩ := exists_total_eq_dp hP hσ0 c π n
  exact ⟨Q, hQ, fun s => (hQs s).trans (worstTotal_eq_dp hP hσ0 hπ c n s).symm⟩

/-- Dãy chính sách `(π₀, π₁, …)` chỉ phụ thuộc thời điểm và trạng thái, coi như chính sách có nhớ. -/
def markov (ws : ℕ → S → A → ℝ) : Policy S A := fun hist s a => ws hist.length s a

/-- `𝓛^{π_k} 𝓛^{π_{k+1}} ⋯ 𝓛^{π_{k+n-1}} 0`. -/
noncomputable def bellSeq (P : S → A → S → ℝ) (σ : ℝ) (c : S → A → ℝ) (ws : ℕ → S → A → ℝ) :
    ℕ → ℕ → S → ℝ
  | _, 0 => fun _ => 0
  | k, n + 1 => LPi P σ c (ws k) (bellSeq P σ c ws (k + 1) n)

theorem dp_markov (P : S → A → S → ℝ) (σ : ℝ) (c : S → A → ℝ) (ws : ℕ → S → A → ℝ) (n : ℕ)
    (hist : Hist S A) (s : S) :
    dp P σ c (markov ws) n hist s = bellSeq P σ c ws hist.length n s := by
  induction n generalizing hist s with
  | zero => rfl
  | succ n ih =>
    simp only [dp, bellSeq, LPi, ih, List.length_append, List.length_cons, List.length_nil,
      Nat.zero_add]
    rfl

/-- Công thức thứ hai của mục 4: với dãy chính sách `(π₀, π₁, …)`, giá trị `n` bước xấu nhất là
`(𝓛^{π₀} 𝓛^{π₁} ⋯ 𝓛^{π_{n-1}} 0)(s)`. -/
theorem worstTotal_markov (hP : IsKernel P) (hσ0 : 0 ≤ σ) {ws : ℕ → S → A → ℝ}
    (hws : ∀ k s, IsProb (ws k s)) (c : S → A → ℝ) (n : ℕ) (s : S) :
    worstTotal P σ c (markov ws) n s = bellSeq P σ c ws 0 n s := by
  rw [worstTotal_eq_dp hP hσ0 (π := markov ws) (fun hist s => hws hist.length s) c n s]
  exact dp_markov P σ c ws n [] s

end DP

end RCAMDP
