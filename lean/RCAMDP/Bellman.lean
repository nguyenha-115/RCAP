import RCAMDP.Ball
import Mathlib.Topology.MetricSpace.Contracting
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
# Bổ đề 1: co theo độ trải, nghiệm của phương trình Bellman bền vững

Chứng minh một lần cho toán tử tổng quát `bell`, trong đó phép gộp theo hành động `m s` chỉ cần đơn
điệu, giao hoán với cộng hằng số và với nhân hằng số không âm. Hai trường hợp riêng cần dùng:
trung bình theo một chính sách dừng (`LPi`) và cực đại theo hành động (`LOpt`).
-/

set_option linter.unusedSectionVars false

namespace RCAMDP

variable {S A : Type*} [Fintype S] [Fintype A]

/-! ## Phép gộp theo hành động -/

/-- Phép gộp theo hành động: đơn điệu, giao hoán với `+ k` và với `k * ·` khi `k ≥ 0`. -/
structure IsAgg (m : (A → ℝ) → ℝ) : Prop where
  mono : ∀ x y : A → ℝ, (∀ a, x a ≤ y a) → m x ≤ m y
  add_const : ∀ (x : A → ℝ) (k : ℝ), m (fun a => x a + k) = m x + k
  const_mul : ∀ (x : A → ℝ) (k : ℝ), 0 ≤ k → m (fun a => k * x a) = k * m x

theorem IsAgg.le_add {m : (A → ℝ) → ℝ} (hm : IsAgg m) {x y : A → ℝ} {d : ℝ}
    (h : ∀ a, x a ≤ y a + d) : m x ≤ m y + d :=
  (hm.mono x (fun a => y a + d) h).trans_eq (hm.add_const y d)

theorem isAgg_avg {w : A → ℝ} (hw : IsProb w) : IsAgg fun x : A → ℝ => ∑ a, w a * x a where
  mono _ _ h := sum_le_sum_of_weight hw.1 h
  add_const x k := sum_add_const hw.2 x k
  const_mul x k _ := sum_const_mul w x k

theorem isAgg_sup [Nonempty A] : IsAgg fun x : A → ℝ => ⨆ a, x a where
  mono x y h := ciSup_mono (Set.finite_range y).bddAbove h
  add_const x k := by
    apply le_antisymm
    · exact ciSup_le fun a => by linarith [le_ciSup (Set.finite_range x).bddAbove a]
    · have h1 : (⨆ a, x a) ≤ (⨆ a, (x a + k)) - k := ciSup_le fun a => by
        linarith [le_ciSup (Set.finite_range fun a => x a + k).bddAbove a]
      linarith
  const_mul x k hk := (Real.mul_iSup_of_nonneg hk x).symm

/-- Toán tử Bellman bền vững với phép gộp theo hành động tùy ý. -/
noncomputable def bell (P : S → A → S → ℝ) (σ : ℝ) (m : S → (A → ℝ) → ℝ) (c : S → A → ℝ)
    (h : S → ℝ) (s : S) : ℝ :=
  m s fun a => c s a + worst σ (P s a) h

theorem LPi_eq_bell (P : S → A → S → ℝ) (σ : ℝ) (c w : S → A → ℝ) :
    LPi P σ c w = bell P σ (fun s x => ∑ a, w s a * x a) c := rfl

theorem LOpt_eq_bell (P : S → A → S → ℝ) (σ : ℝ) (c : S → A → ℝ) :
    LOpt P σ c = bell P σ (fun _ x => ⨆ a, x a) c := rfl

/-! ## Độ trải -/

section Span
variable [Nonempty S]

theorem sub_le_sp (h : S → ℝ) (s t : S) : h s - h t ≤ sp h := by
  unfold sp
  linarith [le_ciSup' h s, ciInf_le' h t]

theorem sp_le {h : S → ℝ} {K : ℝ} (hK : ∀ s t, h s - h t ≤ K) : sp h ≤ K := by
  obtain ⟨s, hs⟩ := exists_eq_ciSup_of_finite (f := h)
  obtain ⟨t, ht⟩ := exists_eq_ciInf_of_finite (f := h)
  unfold sp
  rw [← hs, ← ht]
  exact hK s t

theorem sp_nonneg (h : S → ℝ) : 0 ≤ sp h := by
  obtain ⟨s⟩ := ‹Nonempty S›
  simpa using sub_le_sp h s s

theorem sub_le_rng (c : S → A → ℝ) (s t : S) (a b : A) : c s a - c t b ≤ rng c := by
  unfold rng
  have h1 := le_ciSup (Set.finite_range fun x : S × A => c x.1 x.2).bddAbove (s, a)
  have h2 := ciInf_le (Set.finite_range fun x : S × A => c x.1 x.2).bddBelow (t, b)
  simp only at h1 h2
  linarith

end Span

/-! ## So sánh hai lần áp dụng toán tử -/

section General
variable [Nonempty S] {P : S → A → S → ℝ} {σ : ℝ} {m : S → (A → ℝ) → ℝ}

theorem bell_mono (hP : IsKernel P) (hσ0 : 0 ≤ σ) (hm : ∀ s, IsAgg (m s)) {c c' : S → A → ℝ}
    {h h' : S → ℝ} {d e : ℝ} (hd : ∀ t, h t ≤ h' t + d) (he : ∀ s a, c s a ≤ c' s a + e) (s : S) :
    bell P σ m c h s ≤ bell P σ m c' h' s + (e + d) := by
  refine (hm s).le_add fun a => ?_
  have h1 := worst_mono hσ0 (hP s a) hd
  rw [worst_add_const hσ0 (hP s a)] at h1
  linarith [he s a]

/-- So sánh chính: phần đổi của `f_p` gồm `σ (min h - min h')`, giống nhau ở mọi `(s,a)`, và một phần
co với hệ số `1 - σ`. -/
theorem bell_le (hP : IsKernel P) (hσ0 : 0 ≤ σ) (hσ1 : σ ≤ 1) (hm : ∀ s, IsAgg (m s))
    {c c' : S → A → ℝ} {h h' : S → ℝ} {d e : ℝ} (hd : ∀ t, h t ≤ h' t + d)
    (s : S) (he : ∀ a, c s a ≤ c' s a + e) :
    bell P σ m c h s ≤
      bell P σ m c' h' s + (e + (1 - σ) * d + σ * ((⨅ t, h t) - ⨅ t, h' t)) := by
  refine (hm s).le_add fun a => ?_
  have h1 := phi_le_add hσ0 hσ1 (hP s a) hd
  unfold phi at h1
  linarith [he a]

/-- Dạng hai điểm của tính co theo độ trải, cho hai phần thưởng khác nhau. -/
theorem bell_sub_sub_le (hP : IsKernel P) (hσ0 : 0 ≤ σ) (hσ1 : σ ≤ 1) (hm : ∀ s, IsAgg (m s))
    (c c' : S → A → ℝ) (h h' : S → ℝ) (s t : S) [Nonempty A] :
    (bell P σ m c h s - bell P σ m c' h' s) - (bell P σ m c h t - bell P σ m c' h' t) ≤
      rng (fun s a => c s a - c' s a) + (1 - σ) * sp (fun s => h s - h' s) := by
  obtain ⟨i, hi⟩ := exists_eq_ciSup_of_finite (f := fun s => h s - h' s)
  obtain ⟨j, hj⟩ := exists_eq_ciInf_of_finite (f := fun s => h s - h' s)
  obtain ⟨x, hx⟩ := exists_eq_ciSup_of_finite (f := fun x : S × A => c x.1 x.2 - c' x.1 x.2)
  obtain ⟨y, hy⟩ := exists_eq_ciInf_of_finite (f := fun x : S × A => c x.1 x.2 - c' x.1 x.2)
  have hd1 : ∀ t, h t ≤ h' t + (h i - h' i) := fun t => by
    have := le_ciSup' (fun s => h s - h' s) t
    linarith
  have hd2 : ∀ t, h' t ≤ h t + -(h j - h' j) := fun t => by
    have := ciInf_le' (fun s => h s - h' s) t
    linarith
  have he1 : ∀ s a, c s a ≤ c' s a + (c x.1 x.2 - c' x.1 x.2) := fun s a => by
    have := le_ciSup (Set.finite_range fun x : S × A => c x.1 x.2 - c' x.1 x.2).bddAbove (s, a)
    simp only at this hx
    linarith
  have he2 : ∀ s a, c' s a ≤ c s a + -(c y.1 y.2 - c' y.1 y.2) := fun s a => by
    have := ciInf_le (Set.finite_range fun x : S × A => c x.1 x.2 - c' x.1 x.2).bddBelow (s, a)
    simp only at this hy
    linarith
  have h1 := bell_le hP hσ0 hσ1 hm hd1 s (he1 s)
  have h2 := bell_le hP hσ0 hσ1 hm hd2 t (he2 t)
  unfold sp rng
  rw [← hi, ← hj, ← hx, ← hy]
  linarith

/-- **Bổ đề 1(a), dạng chung**: toán tử co độ trải với hệ số `1 - σ`. -/
theorem bell_contract [Nonempty A] (hP : IsKernel P) (hσ0 : 0 ≤ σ) (hσ1 : σ ≤ 1)
    (hm : ∀ s, IsAgg (m s)) (c : S → A → ℝ) (h h' : S → ℝ) :
    sp (fun s => bell P σ m c h s - bell P σ m c h' s) ≤ (1 - σ) * sp (fun s => h s - h' s) := by
  refine sp_le fun s t => ?_
  have h1 := bell_sub_sub_le hP hσ0 hσ1 hm c c h h' s t
  have h2 : rng (fun s a => c s a - c s a) = 0 := by simp [rng]
  linarith

/-! ## Nghiệm của phương trình `g + h = T h` -/

/-- `(g,h)` thỏa `g + h = T h`. -/
def IsSol (P : S → A → S → ℝ) (σ : ℝ) (m : S → (A → ℝ) → ℝ) (c : S → A → ℝ) (g : ℝ)
    (h : S → ℝ) : Prop := ∀ s, g + h s = bell P σ m c h s

/-- Gain đơn điệu theo phần thưởng (chỉ dùng tính đơn điệu của toán tử, không cần tính co). -/
theorem gain_le (hP : IsKernel P) (hσ0 : 0 ≤ σ) (hm : ∀ s, IsAgg (m s)) {c c' : S → A → ℝ}
    {g g' : ℝ} {h h' : S → ℝ} (hs : IsSol P σ m c g h) (hs' : IsSol P σ m c' g' h') {e : ℝ}
    (he : ∀ s a, c s a ≤ c' s a + e) : g ≤ g' + e := by
  obtain ⟨i, hi⟩ := exists_eq_ciSup_of_finite (f := fun s => h s - h' s)
  have hd : ∀ t, h t ≤ h' t + (h i - h' i) := fun t => by
    have := le_ciSup' (fun s => h s - h' s) t
    linarith
  have h1 := bell_mono hP hσ0 hm hd he i
  rw [← hs i, ← hs' i] at h1
  linarith

theorem gain_unique (hP : IsKernel P) (hσ0 : 0 ≤ σ) (hm : ∀ s, IsAgg (m s)) {c : S → A → ℝ}
    {g g' : ℝ} {h h' : S → ℝ} (hs : IsSol P σ m c g h) (hs' : IsSol P σ m c g' h') : g = g' := by
  apply le_antisymm
  · simpa using gain_le hP hσ0 hm hs hs' (e := 0) (by simp)
  · simpa using gain_le hP hσ0 hm hs' hs (e := 0) (by simp)

/-- (A.6a), ý thứ hai, dạng chung: `sp(h - h') ≤ rng(c - c')/σ`. -/
theorem sp_bias_sub_le [Nonempty A] (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hm : ∀ s, IsAgg (m s)) {c c' : S → A → ℝ} {g g' : ℝ} {h h' : S → ℝ}
    (hs : IsSol P σ m c g h) (hs' : IsSol P σ m c' g' h') :
    sp (fun s => h s - h' s) ≤ rng (fun s a => c s a - c' s a) / σ := by
  have h1 : sp (fun s => h s - h' s) ≤
      rng (fun s a => c s a - c' s a) + (1 - σ) * sp (fun s => h s - h' s) := by
    refine sp_le fun s t => ?_
    have h2 := bell_sub_sub_le hP hσ0.le hσ1 hm c c' h h' s t
    rw [← hs s, ← hs' s, ← hs t, ← hs' t] at h2
    linarith
  rw [le_div_iff₀ hσ0]
  linarith

/-- Nghiệm tầm thường khi phần thưởng bằng 0. -/
theorem isSol_zero (hP : IsKernel P) (hσ0 : 0 ≤ σ) (hm : ∀ s, IsAgg (m s)) :
    IsSol P σ m (fun _ _ => 0) 0 (fun _ => 0) := by
  intro s
  have h1 := (hm s).const_mul (fun _ => 0) 0 le_rfl
  simp only [zero_mul, mul_zero] at h1
  simp only [bell, worst_zero hσ0 (hP s _), add_zero]
  exact h1.symm

/-- (A.6a), ý thứ nhất, dạng chung: `sp(h) ≤ rng(c)/σ`. -/
theorem sp_bias_le [Nonempty A] (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hm : ∀ s, IsAgg (m s)) {c : S → A → ℝ} {g : ℝ} {h : S → ℝ} (hs : IsSol P σ m c g h) :
    sp h ≤ rng c / σ := by
  simpa using sp_bias_sub_le hP hσ0 hσ1 hm hs (isSol_zero hP hσ0.le hm)

/-- Bias duy nhất sai khác một hằng số. -/
theorem bias_unique [Nonempty A] (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hm : ∀ s, IsAgg (m s)) {c : S → A → ℝ} {g g' : ℝ} {h h' : S → ℝ}
    (hs : IsSol P σ m c g h) (hs' : IsSol P σ m c g' h') : ∃ k, ∀ s, h s = h' s + k := by
  have h1 := sp_bias_sub_le hP hσ0 hσ1 hm hs hs'
  have h2 : rng (fun s a => c s a - c s a) = 0 := by simp [rng]
  rw [h2, zero_div] at h1
  obtain ⟨t⟩ := ‹Nonempty S›
  refine ⟨h t - h' t, fun s => ?_⟩
  have h3 := sub_le_sp (fun s => h s - h' s) s t
  have h4 := sub_le_sp (fun s => h s - h' s) t s
  linarith

/-! ## Tồn tại nghiệm: điểm bất động của toán tử co theo chuẩn max -/

/-- `H` là điểm bất động của `H(s) = m_s [c(s,a) + φ_{P_{sa}}(H)]`. Đây là cách chuẩn hóa bias dùng
trong toàn bộ chứng minh: khi đó `g = σ · min H`. -/
def IsFix (P : S → A → S → ℝ) (σ : ℝ) (m : S → (A → ℝ) → ℝ) (c : S → A → ℝ) (H : S → ℝ) : Prop :=
  ∀ s, H s = m s fun a => c s a + phi σ (P s a) H

theorem exists_fix (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hm : ∀ s, IsAgg (m s))
    (c : S → A → ℝ) : ∃ H, IsFix P σ m c H := by
  have h1σ : 0 ≤ 1 - σ := by linarith
  let F : (S → ℝ) → (S → ℝ) := fun H s => m s fun a => c s a + phi σ (P s a) H
  have key : ∀ (G G' : S → ℝ) (s : S), F G s ≤ F G' s + (1 - σ) * dist G G' := by
    intro G G' s
    refine (hm s).le_add fun a => ?_
    have hd : ∀ t, G t ≤ G' t + dist G G' := fun t => by
      have h1 := dist_le_pi_dist G G' t
      rw [Real.dist_eq] at h1
      linarith [le_abs_self (G t - G' t)]
    linarith [phi_le_add hσ0.le hσ1 (hP s a) hd]
  have hF : ∀ G G' : S → ℝ, dist (F G) (F G') ≤ (1 - σ) * dist G G' := by
    intro G G'
    rw [dist_pi_le_iff (mul_nonneg h1σ dist_nonneg)]
    intro s
    have h1 := key G G' s
    have h2 := key G' G s
    rw [dist_comm G' G] at h2
    rw [Real.dist_eq, abs_le]
    constructor <;> linarith
  have hc : ContractingWith (Real.toNNReal (1 - σ)) F := by
    refine ⟨?_, LipschitzWith.of_dist_le_mul fun x y => ?_⟩
    · rw [← NNReal.coe_lt_coe, Real.coe_toNNReal _ h1σ, NNReal.coe_one]
      linarith
    · rw [Real.coe_toNNReal _ h1σ]
      exact hF x y
  exact ⟨hc.fixedPoint F, fun s => (congrFun hc.fixedPoint_isFixedPt s).symm⟩

/-- Từ điểm bất động suy ra nghiệm của phương trình Bellman, với `g = σ · min H`. -/
theorem IsFix.isSol (hm : ∀ s, IsAgg (m s)) {c : S → A → ℝ} {H : S → ℝ}
    (hH : IsFix P σ m c H) : IsSol P σ m c (σ * ⨅ t, H t) H := by
  intro s
  have h1 := (hm s).add_const (fun a => c s a + phi σ (P s a) H) (σ * ⨅ t, H t)
  rw [← hH s] at h1
  rw [add_comm, ← h1]
  unfold bell
  congr 1
  ext a
  unfold phi
  ring

/-- So sánh hai điểm bất động: `c ≤ c' + e` thì `H ≤ H' + e/σ`. -/
theorem IsFix.le (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hm : ∀ s, IsAgg (m s))
    {c c' : S → A → ℝ} {H H' : S → ℝ} (hH : IsFix P σ m c H) (hH' : IsFix P σ m c' H') {e : ℝ}
    (he : ∀ s a, c s a ≤ c' s a + e) (s : S) : H s ≤ H' s + e / σ := by
  obtain ⟨i, hi⟩ := exists_eq_ciSup_of_finite (f := fun s => H s - H' s)
  have hd : ∀ t, H t ≤ H' t + (H i - H' i) := fun t => by
    have := le_ciSup' (fun s => H s - H' s) t
    linarith
  have h1 : H i ≤ H' i + (e + (1 - σ) * (H i - H' i)) := by
    have h2 : (m i fun a => c i a + phi σ (P i a) H) ≤
        (m i fun a => c' i a + phi σ (P i a) H') + (e + (1 - σ) * (H i - H' i)) :=
      (hm i).le_add fun a => by linarith [he i a, phi_le_add hσ0.le hσ1 (hP i a) hd]
    rwa [← hH i, ← hH' i] at h2
  have h3 : H i - H' i ≤ e / σ := by
    rw [le_div_iff₀ hσ0]
    linarith
  linarith [hd s]

theorem isFix_zero (hP : IsKernel P) (hσ0 : 0 ≤ σ) (hm : ∀ s, IsAgg (m s)) :
    IsFix P σ m (fun _ _ => 0) (fun _ => 0) := by
  intro s
  have h1 := (hm s).const_mul (fun _ => 0) 0 le_rfl
  simp only [zero_mul, mul_zero] at h1
  simp only [phi_zero hσ0 (hP s _), add_zero]
  exact h1.symm

theorem IsFix.nonneg (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hm : ∀ s, IsAgg (m s))
    {c : S → A → ℝ} {H : S → ℝ} (hH : IsFix P σ m c H) (hc : ∀ s a, 0 ≤ c s a) (s : S) :
    0 ≤ H s := by
  have := IsFix.le hP hσ0 hσ1 hm (isFix_zero hP hσ0.le hm) hH (e := 0) (by simpa using hc) s
  simpa using this

theorem IsFix.le_div (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hm : ∀ s, IsAgg (m s))
    {c : S → A → ℝ} {H : S → ℝ} (hH : IsFix P σ m c H) {M : ℝ} (hc : ∀ s a, c s a ≤ M) (s : S) :
    H s ≤ M / σ := by
  have := IsFix.le hP hσ0 hσ1 hm hH (isFix_zero hP hσ0.le hm) (e := M) (by simpa using hc) s
  simpa using this

/-- Lặp toán tử: `T^n h = h + n g` nếu `(g,h)` là nghiệm. -/
theorem iterate_sol (hP : IsKernel P) (hσ0 : 0 ≤ σ) (hm : ∀ s, IsAgg (m s)) {c : S → A → ℝ}
    {g : ℝ} {h : S → ℝ} (hs : IsSol P σ m c g h) (n : ℕ) (s : S) :
    (bell P σ m c)^[n] h s = h s + n * g := by
  induction n generalizing s with
  | zero => simp
  | succ n ih =>
    rw [Function.iterate_succ_apply']
    have h1 : (bell P σ m c)^[n] h = fun t => h t + n * g := funext ih
    rw [h1]
    have h2 : bell P σ m c (fun t => h t + n * g) s = bell P σ m c h s + n * g := by
      apply le_antisymm
      · simpa using bell_mono hP hσ0 hm (c := c) (c' := c) (h := fun t => h t + n * g) (h' := h)
          (d := n * g) (e := 0) (fun t => le_rfl) (by simp) s
      · have := bell_mono hP hσ0 hm (c := c) (c' := c) (h := h) (h' := fun t => h t + n * g)
          (d := -(n * g)) (e := 0) (fun t => by simp) (by simp) s
        linarith
    rw [h2, ← hs s]
    push_cast
    ring

/-- `T^n` không giãn theo chuẩn max. -/
theorem iterate_le (hP : IsKernel P) (hσ0 : 0 ≤ σ) (hm : ∀ s, IsAgg (m s)) (c : S → A → ℝ)
    {v v' : S → ℝ} {d : ℝ} (hd : ∀ t, v t ≤ v' t + d) (n : ℕ) (s : S) :
    (bell P σ m c)^[n] v s ≤ (bell P σ m c)^[n] v' s + d := by
  induction n generalizing s with
  | zero => simpa using hd s
  | succ n ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
    simpa using bell_mono hP hσ0 hm (c := c) (c' := c) (e := 0) ih (by simp) s

end General

end RCAMDP
