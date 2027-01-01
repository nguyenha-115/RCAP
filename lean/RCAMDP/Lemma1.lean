import RCAMDP.Value

/-!
# Bổ đề 1 (mục 6.1, Phụ lục A.1) và phần tương ứng cho toán tử tối ưu (đầu Phụ lục A.6)
-/

set_option linter.unusedSectionVars false

open Filter Topology

namespace RCAMDP

variable {S A : Type*} [Fintype S] [Fintype A] [Nonempty S]
variable {P : S → A → S → ℝ} {σ : ℝ}

/-- Lặp toán tử từ mọi hàm khởi đầu `v`: `(1/n) Tⁿ v → g`. -/
theorem tendsto_iterate {m : S → (A → ℝ) → ℝ} (hP : IsKernel P) (hσ0 : 0 ≤ σ)
    (hm : ∀ s, IsAgg (m s)) {c : S → A → ℝ} {g : ℝ} {h : S → ℝ} (hs : IsSol P σ m c g h)
    (v : S → ℝ) (s : S) :
    Tendsto (fun n : ℕ => (1 / (n : ℝ)) * (bell P σ m c)^[n] v s) atTop (𝓝 g) := by
  have hd1 : ∀ t, v t ≤ h t + ⨆ t, (v t - h t) := fun t => by
    linarith [le_ciSup' (fun t => v t - h t) t]
  have hd2 : ∀ t, h t ≤ v t + ⨆ t, (h t - v t) := fun t => by
    linarith [le_ciSup' (fun t => h t - v t) t]
  obtain ⟨d1, hd1'⟩ : ∃ d, d = ⨆ t, (v t - h t) := ⟨_, rfl⟩
  obtain ⟨d2, hd2'⟩ : ∃ d, d = ⨆ t, (h t - v t) := ⟨_, rfl⟩
  rw [← hd1'] at hd1
  rw [← hd2'] at hd2
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le (tendsto_lower g (d2 - h s) 0)
    (tendsto_lower g (-(h s + d1)) 0) (fun n => ?_) (fun n => ?_)
  · have h1 := iterate_le hP hσ0 hm c hd2 n s
    rw [iterate_sol hP hσ0 hm hs] at h1
    exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  · have h1 := iterate_le hP hσ0 hm c hd1 n s
    rw [iterate_sol hP hσ0 hm hs] at h1
    exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)

theorem rng_le_one {c : S → A → ℝ} [Nonempty A] (hc : ∀ s a, 0 ≤ c s a ∧ c s a ≤ 1) :
    rng c ≤ 1 := by
  obtain ⟨x, hx⟩ := exists_eq_ciSup_of_finite (f := fun x : S × A => c x.1 x.2)
  obtain ⟨y, hy⟩ := exists_eq_ciInf_of_finite (f := fun x : S × A => c x.1 x.2)
  unfold rng
  rw [← hx, ← hy]
  linarith [(hc x.1 x.2).2, (hc y.1 y.2).1]

/-! ## Chính sách dừng -/

section Stationary
variable {w : S → A → ℝ}

theorem isAgg_of_stationary (hw : IsStationary w) :
    ∀ s, IsAgg fun x : A → ℝ => ∑ a, w s a * x a := fun s => isAgg_avg (hw s)

theorem isPolicy_stat (hw : IsStationary w) : IsPolicy (stat w) := fun _ s => hw s

/-- **Bổ đề 1(a).** `sp(𝓛_c^π h - 𝓛_c^π h') ≤ (1-σ) sp(h - h')` với mọi `h, h'`. -/
theorem lemma1a [Nonempty A] (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hw : IsStationary w)
    (c : S → A → ℝ) (h h' : S → ℝ) :
    sp (fun s => LPi P σ c w h s - LPi P σ c w h' s) ≤ (1 - σ) * sp (fun s => h s - h' s) :=
  bell_contract hP hσ0.le hσ1 (isAgg_of_stationary hw) c h h'

/-- **Bổ đề 1(b), tồn tại.** Phương trình `g + h = 𝓛_c^π h` luôn có nghiệm. -/
theorem lemma1b_exists (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hw : IsStationary w)
    (c : S → A → ℝ) : ∃ g h, IsSolPi P σ c w g h := by
  obtain ⟨H, hH⟩ := exists_fix hP hσ0 hσ1 (isAgg_of_stationary hw) c
  exact ⟨_, H, hH.isSol (isAgg_of_stationary hw)⟩

/-- **Bổ đề 1(b), duy nhất.** `g` duy nhất, `h` duy nhất sai khác một hằng số. -/
theorem lemma1b_unique [Nonempty A] (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hw : IsStationary w) {c : S → A → ℝ} {g g' : ℝ} {h h' : S → ℝ}
    (hs : IsSolPi P σ c w g h) (hs' : IsSolPi P σ c w g' h') :
    g = g' ∧ ∃ k, ∀ s, h s = h' s + k :=
  ⟨gain_unique hP hσ0.le (isAgg_of_stationary hw) hs hs',
    bias_unique hP hσ0 hσ1 (isAgg_of_stationary hw) hs hs'⟩

/-- **Bổ đề 1(b), độ trải.** `sp(h) ≤ (max c - min c)/σ`. -/
theorem lemma1b_span [Nonempty A] (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hw : IsStationary w) {c : S → A → ℝ} {g : ℝ} {h : S → ℝ} (hs : IsSolPi P σ c w g h) :
    sp h ≤ rng c / σ :=
  sp_bias_le hP hσ0 hσ1 (isAgg_of_stationary hw) hs

/-- **Bổ đề 1(b), độ trải, đúng như báo cáo.** Khi `c` nằm trong `[0,1]`: `sp(h) ≤ 1/σ`. -/
theorem lemma1b_span_one [Nonempty A] (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hw : IsStationary w) {c : S → A → ℝ} (hc : ∀ s a, 0 ≤ c s a ∧ c s a ≤ 1) {g : ℝ} {h : S → ℝ}
    (hs : IsSolPi P σ c w g h) : sp h ≤ 1 / σ :=
  (lemma1b_span hP hσ0 hσ1 hw hs).trans (div_le_div_of_nonneg_right (rng_le_one hc) hσ0.le)

theorem gainPi_spec (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hw : IsStationary w)
    (c : S → A → ℝ) : ∃ h, IsSolPi P σ c w (gainPi P σ c w) h :=
  Classical.epsilon_spec (p := fun g => ∃ h, IsSolPi P σ c w g h)
    (lemma1b_exists hP hσ0 hσ1 hw c)

theorem gainPi_eq (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hw : IsStationary w)
    {c : S → A → ℝ} {g : ℝ} {h : S → ℝ} (hs : IsSolPi P σ c w g h) : gainPi P σ c w = g := by
  obtain ⟨h', hs'⟩ := gainPi_spec hP hσ0 hσ1 hw c
  exact gain_unique hP hσ0.le (isAgg_of_stationary hw) hs' hs

/-- **Bổ đề 1(b), lặp giá trị.** `(1/n) (𝓛_c^π)ⁿ v → g_c^π` với mọi `v`. -/
theorem lemma1b_iterate (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hw : IsStationary w)
    (c : S → A → ℝ) (v : S → ℝ) (s : S) :
    Tendsto (fun n : ℕ => (1 / (n : ℝ)) * (LPi P σ c w)^[n] v s) atTop (𝓝 (gainPi P σ c w)) := by
  obtain ⟨h, hs⟩ := gainPi_spec hP hσ0 hσ1 hw c
  exact tendsto_iterate hP hσ0.le (isAgg_of_stationary hw) hs v s

theorem dp_stat (P : S → A → S → ℝ) (σ : ℝ) (c w : S → A → ℝ) (n : ℕ) (hist : Hist S A) (s : S) :
    dp P σ c (stat w) n hist s = (LPi P σ c w)^[n] (fun _ => 0) s := by
  induction n generalizing hist s with
  | zero => rfl
  | succ n ih =>
    rw [Function.iterate_succ_apply']
    simp only [dp, ih]
    rfl

/-- Với chính sách dừng, trung bình `n` bước xấu nhất hội tụ về `g_c^π`, từ mọi trạng thái đầu. -/
theorem tendsto_worstTotal_stat (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hw : IsStationary w) (c : S → A → ℝ) (s : S) :
    Tendsto (fun n : ℕ => (1 / (n : ℝ)) * worstTotal P σ c (stat w) n s) atTop
      (𝓝 (gainPi P σ c w)) := by
  have h1 := lemma1b_iterate hP hσ0 hσ1 hw c (fun _ => 0) s
  refine h1.congr fun n => ?_
  rw [worstTotal_eq_dp hP hσ0.le (isPolicy_stat hw), dp_stat]

/-- **Bổ đề 1(b), ý cuối.** `J_c(π; s) = g_c^π` với mọi trạng thái đầu `s`. -/
theorem lemma1b_value (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hw : IsStationary w)
    (c : S → A → ℝ) (s : S) : Jat P σ c (stat w) s = gainPi P σ c w :=
  (tendsto_worstTotal_stat hP hσ0 hσ1 hw c s).liminf_eq

theorem J_stat (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hw : IsStationary w)
    (c : S → A → ℝ) : J P σ c (stat w) = gainPi P σ c w := by
  rw [J_eq_iInf_Jat hP hσ0.le (isPolicy_stat hw)]
  simp only [lemma1b_value hP hσ0 hσ1 hw c]
  exact ciInf_const

end Stationary

/-! ## Toán tử tối ưu -/

section Optimal
variable [Nonempty A]

theorem isAgg_opt : ∀ _ : S, IsAgg fun x : A → ℝ => ⨆ a, x a := fun _ => isAgg_sup

/-- **Bổ đề 1(a) cho toán tử tối ưu** (đầu Phụ lục A.6). -/
theorem lemma1a_opt (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (c : S → A → ℝ)
    (h h' : S → ℝ) :
    sp (fun s => LOpt P σ c h s - LOpt P σ c h' s) ≤ (1 - σ) * sp (fun s => h s - h' s) :=
  bell_contract hP hσ0.le hσ1 isAgg_opt c h h'

/-- **Phương trình Bellman tối ưu có nghiệm** (đầu Phụ lục A.6). -/
theorem lemma1b_opt_exists (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (c : S → A → ℝ) :
    ∃ g h, IsSolOpt P σ c g h := by
  obtain ⟨H, hH⟩ := exists_fix hP hσ0 hσ1 isAgg_opt c
  exact ⟨_, H, hH.isSol isAgg_opt⟩

/-- **`g⋆_c` duy nhất, `h⋆_c` duy nhất sai khác một hằng số** (đầu Phụ lục A.6). -/
theorem lemma1b_opt_unique (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) {c : S → A → ℝ}
    {g g' : ℝ} {h h' : S → ℝ} (hs : IsSolOpt P σ c g h) (hs' : IsSolOpt P σ c g' h') :
    g = g' ∧ ∃ k, ∀ s, h s = h' s + k :=
  ⟨gain_unique hP hσ0.le isAgg_opt hs hs', bias_unique hP hσ0 hσ1 isAgg_opt hs hs'⟩

/-- **(A.6a), ý thứ nhất.** `sp(h⋆_c) ≤ rng(c)/σ`. -/
theorem lemma1b_opt_span (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) {c : S → A → ℝ} {g : ℝ}
    {h : S → ℝ} (hs : IsSolOpt P σ c g h) : sp h ≤ rng c / σ :=
  sp_bias_le hP hσ0 hσ1 isAgg_opt hs

/-- **(A.6a), ý thứ hai.** `sp(h⋆_c - h⋆_{c'}) ≤ rng(c - c')/σ`. -/
theorem A6a_second (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) {c c' : S → A → ℝ} {g g' : ℝ}
    {h h' : S → ℝ} (hs : IsSolOpt P σ c g h) (hs' : IsSolOpt P σ c' g' h') :
    sp (fun s => h s - h' s) ≤ rng (fun s a => c s a - c' s a) / σ :=
  sp_bias_sub_le hP hσ0 hσ1 isAgg_opt hs hs'

theorem gstar_spec (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (c : S → A → ℝ) :
    ∃ h, IsSolOpt P σ c (gstar P σ c) h :=
  Classical.epsilon_spec (p := fun g => ∃ h, IsSolOpt P σ c g h) (lemma1b_opt_exists hP hσ0 hσ1 c)

theorem gstar_eq (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) {c : S → A → ℝ} {g : ℝ}
    {h : S → ℝ} (hs : IsSolOpt P σ c g h) : gstar P σ c = g := by
  obtain ⟨h', hs'⟩ := gstar_spec hP hσ0 hσ1 c
  exact gain_unique hP hσ0.le isAgg_opt hs' hs

/-- `g⋆` đơn điệu và 1-Lipschitz theo phần thưởng. -/
theorem gstar_le_add (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) {c c' : S → A → ℝ} {e : ℝ}
    (he : ∀ s a, c s a ≤ c' s a + e) : gstar P σ c ≤ gstar P σ c' + e := by
  obtain ⟨h, hs⟩ := gstar_spec hP hσ0 hσ1 c
  obtain ⟨h', hs'⟩ := gstar_spec hP hσ0 hσ1 c'
  exact gain_le hP hσ0.le isAgg_opt hs hs' he

theorem gstar_zero (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) :
    gstar P σ (fun _ _ => 0) = 0 :=
  gstar_eq hP hσ0 hσ1 (isSol_zero hP hσ0.le isAgg_opt)

theorem gstar_le (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) {c : S → A → ℝ} {M : ℝ}
    (hc : ∀ s a, c s a ≤ M) : gstar P σ c ≤ M := by
  have h1 := gstar_le_add hP hσ0 hσ1 (c := c) (c' := fun _ _ => 0) (e := M) (by simpa using hc)
  rwa [gstar_zero hP hσ0 hσ1, zero_add] at h1

/-- Thuần nhất dương: `g⋆_{k c} = k g⋆_c` với `k ≥ 0`. -/
theorem gstar_const_mul (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (c : S → A → ℝ) {k : ℝ}
    (hk : 0 ≤ k) : gstar P σ (fun s a => k * c s a) = k * gstar P σ c := by
  obtain ⟨h, hs⟩ := gstar_spec hP hσ0 hσ1 c
  refine gstar_eq hP hσ0 hσ1 (h := fun s => k * h s) fun s => ?_
  have h1 := (isAgg_sup (A := A)).const_mul (fun a => c s a + worst σ (P s a) h) k hk
  have h2 : LOpt P σ (fun s a => k * c s a) (fun s => k * h s) s =
      ⨆ a, k * (c s a + worst σ (P s a) h) := by
    unfold LOpt
    congr 1
    ext a
    rw [worst_const_mul hσ0.le (hP s a) h hk]
    ring
  rw [h2, h1, ← mul_add]
  exact congrArg (k * ·) (hs s)

end Optimal

end RCAMDP
