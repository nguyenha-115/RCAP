import RCAMDP.Prop11

/-!
# Mệnh đề 17(a)-(b), và vài nhận xét trong Phụ lục A.6

* `prop17a`: hiệu `ρ⋆ - J_r(π)` là cận trên cho phần còn thua tối ưu; mọi `λ ≥ 0` cũng cho một cận.
* `prop17b`: có chung một mô hình xấu nhất cho `r` và `u` thì chính sách dừng đã tối ưu trong mọi
  chính sách.
* `OPTfixed_eq_rhoStar`: kết luận của Định lý 10 không đổi nếu đối thủ yếu hơn (phải giữ một mô hình
  cố định mãi mãi).
* `rhoStar_eq_sInf_Icc`, `dual_lipschitz`: hai sự kiện dùng để tính `ρ⋆` bằng lưới `λ`.
* `theorem10c_expected`: dạng `4 √((V + 1/σ)/n)` của câu đầu Định lý 10(c).
-/

set_option linter.unusedSectionVars false

open Filter Topology

namespace RCAMDP

variable {S A : Type*} [Fintype S] [Fintype A] [Nonempty S] [Nonempty A]
variable {P : S → A → S → ℝ} {σ : ℝ} {r u : S → A → ℝ} {τ : ℝ}

/-! ## Mệnh đề 17(a) -/

/-- **Mệnh đề 17(a).** Với mọi chính sách thỏa ràng buộc (dừng, luân phiên hay có nhớ): phần còn thua
tối ưu đúng bằng `ρ⋆ - J_r(π)`, và không quá `g⋆_{r+λu} - λτ - J_r(π)` với `λ ≥ 0` bất kỳ. -/
theorem prop17a (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hr : ∀ s a, 0 ≤ r s a ∧ r s a ≤ 1) (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) {π : Policy S A}
    (hπ : IsPolicy π) (hfeas : τ ≤ J P σ u π) :
    0 ≤ OPT P σ r u τ - J P σ r π ∧
      OPT P σ r u τ - J P σ r π = rhoStar P σ r u τ - J P σ r π ∧
      ∀ l, 0 ≤ l → OPT P σ r u τ - J P σ r π ≤
        gstar P σ (fun s a => r s a + l * u s a) - l * τ - J P σ r π := by
  have hτ : τ ≤ gstar P σ u := hfeas.trans (J_le_gstar hP hσ0 hσ1 u hπ)
  rw [OPT_eq_rhoStar hP hσ0 hσ1 hr hu hτ]
  refine ⟨by linarith [theorem10a_rhoStar (r := r) hP hσ0 hσ1 hπ hfeas], rfl, fun l hl => ?_⟩
  linarith [rhoStar_le hP hσ0 hσ1 (fun s a => (hr s a).1) hτ hl]

/-! ## Mệnh đề 17(b) -/

/-- **Mệnh đề 17(b).** `w` là chính sách dừng tối ưu bền vững cho `r + λu`; `W` là một mô hình trong
tập bất định mà dưới nó, từ một trạng thái đầu `s` nào đó, trung bình dài hạn của `r` và của `u` cùng
lúc bằng giá trị xấu nhất `g_r^w` và `g_u^w` (mô hình xấu nhất chung). Nếu thêm `g_u^w ≥ τ` và
`λ (g_u^w - τ) = 0` thì `w` đạt giá trị lớn nhất trong mọi chính sách thỏa ràng buộc, kể cả có nhớ. -/
theorem prop17b (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) {w : S → A → ℝ}
    (hw : IsStationary w) {l : ℝ} (hl : 0 ≤ l)
    (hopt : gainPi P σ (fun s a => r s a + l * u s a) w =
      gstar P σ (fun s a => r s a + l * u s a))
    {W : S → A → S → ℝ} (hW : ∀ s a, W s a ∈ Ball σ (P s a)) (s : S)
    (hWr : Tendsto (fun n : ℕ => (1 / (n : ℝ)) * total r (stat w) (fun _ => W) n [] s) atTop
      (𝓝 (gainPi P σ r w)))
    (hWu : Tendsto (fun n : ℕ => (1 / (n : ℝ)) * total u (stat w) (fun _ => W) n [] s) atTop
      (𝓝 (gainPi P σ u w)))
    (hfeas : τ ≤ gainPi P σ u w) (hslack : l * (gainPi P σ u w - τ) = 0) :
    IsGreatest (feasibleValues P σ r u τ) (J P σ r (stat w)) := by
  have hπ : IsPolicy (stat w) := isPolicy_stat hw
  have hQ : IsAdversary P σ (fun _ => W : Adversary S A) := fun _ s a => hW s a
  have hJr := J_stat hP hσ0 hσ1 hw r
  have hJu := J_stat hP hσ0 hσ1 hw u
  -- Trước `W`, giá trị của `r + λu` bằng `g_r + λ g_u`; giá trị xấu nhất không lớn hơn.
  have h1 : gainPi P σ (fun s a => r s a + l * u s a) w ≤
      gainPi P σ r w + l * gainPi P σ u w := by
    refine le_of_tendsto_of_tendsto
      (tendsto_worstTotal_stat hP hσ0 hσ1 hw (fun s a => r s a + l * u s a) s)
      (hWr.add (hWu.const_mul l)) (Eventually.of_forall fun n => ?_)
    have h2 : (fun s a => r s a + l * u s a) = fun s a => 1 * r s a + l * u s a + 0 := by
      ext s a; ring
    have h3 := total_lin hπ hQ 1 l 0 r u n [] s
    rw [← h2] at h3
    have h4 := worstTotal_le hπ hQ (fun s a => r s a + l * u s a) n s
    rw [h3] at h4
    have h5 := mul_le_mul_of_nonneg_left h4 (show (0 : ℝ) ≤ 1 / (n : ℝ) by positivity)
    refine h5.trans_eq ?_
    ring
  refine ⟨⟨stat w, hπ, hJu ▸ hfeas, rfl⟩, ?_⟩
  rintro _ ⟨π, hπ', hu', rfl⟩
  have h6 := theorem10a hP hσ0 hσ1 r u hπ' hl
  have h7 := mul_le_mul_of_nonneg_left hu' hl
  rw [hJr]
  rw [mul_sub] at hslack
  linarith

/-- Dưới một hàng `W` đạt cực tiểu của bias `h` ở mọi `(s,a)`, trung bình dài hạn của chính sách
dừng hội tụ về đúng gain bền vững. -/
theorem tendsto_total_of_attains (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) {w : S → A → ℝ}
    (hw : IsStationary w) {c : S → A → ℝ} {g : ℝ} {h : S → ℝ} (hs : IsSolPi P σ c w g h)
    {W : S → A → S → ℝ} (hW : ∀ s a, W s a ∈ Ball σ (P s a))
    (hWh : ∀ s a, ∑ t, W s a t * h t = worst σ (P s a) h) (s : S) :
    Tendsto (fun n : ℕ => (1 / (n : ℝ)) * total c (stat w) (fun _ => W) n [] s) atTop
      (𝓝 (gainPi P σ c w)) := by
  have hπ : IsPolicy (stat w) := isPolicy_stat hw
  have hQ : IsAdversary P σ (fun _ => W : Adversary S A) := fun _ s a => hW s a
  rw [gainPi_eq hP hσ0 hσ1 hw hs]
  have hsum : ∀ s, ∑ a, w s a * (c s a + ∑ t, W s a t * h t) = g + h s := fun s => by
    rw [hs s]
    simp only [hWh]
    rfl
  -- Cận trên và cận dưới cùng cỡ `n g + O(1)`.
  have h1 : ∀ n : ℕ, total c (stat w) (fun _ => W) n [] s ≤ n * g + (h s - ⨅ t, h t) := by
    intro n
    have h2 := total_add_expect_le hπ hQ (c := c) (f := fun _ s => h s) (K := g)
      (fun _ s => by simp only [stat]; rw [hsum s, add_comm]) n [] s
    have h3 := expect_mono hπ hQ (f := fun _ _ => ⨅ t, h t) (g := fun _ s => h s)
      (fun _ s => ciInf_le' h s) n [] s
    rw [expect_const hπ hQ] at h3
    linarith
  have h1' : ∀ n : ℕ, n * g + (h s - ⨆ t, h t) ≤ total c (stat w) (fun _ => W) n [] s := by
    intro n
    have h2 := total_add_expect_le hπ hQ (c := fun s a => (-1) * c s a + 0 * c s a + 0)
      (f := fun _ s => (-1) * h s + 0 * h s + 0) (K := -g)
      (fun _ s => by
        have h4 : ∀ a, ((-1) * c s a + 0 * c s a + 0) +
            ∑ t, W s a t * ((-1) * h t + 0 * h t + 0) =
            (-1) * (c s a + ∑ t, W s a t * h t) := fun a => by
          rw [sum_lin (hW s a).2.1]; ring
        simp only [stat, h4]
        rw [sum_const_mul, hsum s]
        linarith) n [] s
    rw [total_lin hπ hQ, expect_lin hπ hQ (-1) 0 0 (fun _ s => h s) (fun _ s => h s)] at h2
    have h3 := expect_mono hπ hQ (f := fun _ s => h s) (g := fun _ _ => ⨆ t, h t)
      (fun _ s => le_ciSup' h s) n [] s
    rw [expect_const hπ hQ] at h3
    linarith
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le (tendsto_lower g (-(h s - ⨆ t, h t)) 0)
    (tendsto_lower g (-(h s - ⨅ t, h t)) 0) (fun n => ?_) (fun n => ?_)
  · exact mul_le_mul_of_nonneg_left (by linarith [h1' n]) (by positivity)
  · exact mul_le_mul_of_nonneg_left (by linarith [h1 n]) (by positivity)

/-- **Mệnh đề 17(b), điều kiện kiểm tra được.** Mô hình xấu nhất chung được cho dưới dạng: ở mọi hàng
`(s,a)`, `W` đạt cực tiểu của cả hai bias bền vững `h_r`, `h_u` của `w` (cách dùng trong A.12(c)). -/
theorem prop17b_bias (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) {w : S → A → ℝ}
    (hw : IsStationary w) {l : ℝ} (hl : 0 ≤ l)
    (hopt : gainPi P σ (fun s a => r s a + l * u s a) w =
      gstar P σ (fun s a => r s a + l * u s a))
    {gr gu : ℝ} {hr hu : S → ℝ} (hsr : IsSolPi P σ r w gr hr) (hsu : IsSolPi P σ u w gu hu)
    {W : S → A → S → ℝ} (hW : ∀ s a, W s a ∈ Ball σ (P s a))
    (hWr : ∀ s a, ∑ t, W s a t * hr t = worst σ (P s a) hr)
    (hWu : ∀ s a, ∑ t, W s a t * hu t = worst σ (P s a) hu)
    (hfeas : τ ≤ gu) (hslack : l * (gu - τ) = 0) :
    IsGreatest (feasibleValues P σ r u τ) (J P σ r (stat w)) := by
  obtain ⟨s⟩ := ‹Nonempty S›
  have hgu := gainPi_eq hP hσ0 hσ1 hw hsu
  exact prop17b hP hσ0 hσ1 hw hl hopt hW s
    (tendsto_total_of_attains hP hσ0 hσ1 hw hsr hW hWr s)
    (tendsto_total_of_attains hP hσ0 hσ1 hw hsu hW hWu s) (hgu ▸ hfeas) (hgu ▸ hslack)

/-! ## Đối thủ yếu hơn: một mô hình cố định mãi mãi -/

/-- Giá trị trước đối thủ yếu nhất: phải chọn **một** mô hình `W` trong tập bất định ngay từ đầu rồi
giữ nguyên ở mọi thời điểm. -/
noncomputable def Jfixed (P : S → A → S → ℝ) (σ : ℝ) (c : S → A → ℝ) (π : Policy S A) : ℝ :=
  ⨅ x : {W : S → A → S → ℝ // ∀ s a, W s a ∈ Ball σ (P s a)} × S,
    liminf (fun n : ℕ => (1 / (n : ℝ)) * total c π (fun _ => x.1.1) n [] x.2) atTop

theorem abs_avg_total_le {π : Policy S A} {Q : Adversary S A} (hπ : IsPolicy π)
    (hQ : IsAdversary P σ Q) {c : S → A → ℝ} {C : ℝ} (hC0 : 0 ≤ C) (hC : ∀ s a, |c s a| ≤ C)
    (s : S) (n : ℕ) : |(1 / (n : ℝ)) * total c π Q n [] s| ≤ C := by
  have h1 := abs_total_le hπ hQ hC n [] s
  rcases Nat.eq_zero_or_pos n with h0 | h0
  · subst h0; simpa using hC0
  · have hn : (0 : ℝ) < n := by exact_mod_cast h0
    rw [abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 1 / n), one_div, inv_mul_eq_div,
      div_le_iff₀ hn]
    linarith

/-- Đối thủ cố định không mạnh hơn đối thủ có nhớ. -/
theorem J_le_Jfixed (hP : IsKernel P) (hσ0 : 0 ≤ σ) {π : Policy S A} (hπ : IsPolicy π)
    (c : S → A → ℝ) : J P σ c π ≤ Jfixed P σ c π := by
  obtain ⟨C, hC0, hC⟩ := exists_abs_bound c
  have : Nonempty ({W : S → A → S → ℝ // ∀ s a, W s a ∈ Ball σ (P s a)} × S) :=
    ⟨⟨⟨P, fun s a => mem_ball_self hσ0 (hP s a)⟩, Classical.arbitrary S⟩⟩
  refine le_ciInf fun x => ?_
  have hQ : IsAdversary P σ (fun _ => x.1.1 : Adversary S A) := fun _ s a => x.1.2 s a
  refine liminf_le_liminf (Eventually.of_forall fun n => mul_le_mul_of_nonneg_left
    ((ciInf_le' (fun s => worstTotal P σ c π n s) x.2).trans (worstTotal_le hπ hQ c n x.2))
    (by positivity)) (isBoundedUnder_ge_of_abs (abs_avg_inf_le hP hσ0 hπ hC0 hC))
    (isCoboundedUnder_ge_of_abs (abs_avg_total_le hπ hQ hC0 hC x.2))

theorem Jfixed_le {π : Policy S A} (hπ : IsPolicy π) (c : S → A → ℝ) {W : S → A → S → ℝ}
    (hW : ∀ s a, W s a ∈ Ball σ (P s a)) (s : S) :
    Jfixed P σ c π ≤ liminf (fun n : ℕ => (1 / (n : ℝ)) * total c π (fun _ => W) n [] s) atTop := by
  obtain ⟨C, hC0, hC⟩ := exists_abs_bound c
  refine ciInf_le (f := fun x : {W : S → A → S → ℝ // ∀ s a, W s a ∈ Ball σ (P s a)} × S =>
    liminf (fun n : ℕ => (1 / (n : ℝ)) * total c π (fun _ => x.1.1) n [] x.2) atTop)
    ⟨-C, ?_⟩ (⟨W, hW⟩, s)
  rintro _ ⟨x, rfl⟩
  have hQ : IsAdversary P σ (fun _ => x.1.1 : Adversary S A) := fun _ s a => x.1.2 s a
  have hb := abs_avg_total_le hπ hQ hC0 hC x.2
  exact le_liminf_of_le (isCoboundedUnder_ge_of_abs hb)
    (Eventually.of_forall fun n => (abs_le.mp (hb n)).1)

/-- Định lý 10(a) vẫn đúng trước đối thủ yếu nhất. -/
theorem theorem10a_fixed (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (r u : S → A → ℝ)
    {π : Policy S A} (hπ : IsPolicy π) {l : ℝ} (hl : 0 ≤ l) :
    Jfixed P σ r π + l * Jfixed P σ u π ≤ gstar P σ (fun s a => r s a + l * u s a) := by
  obtain ⟨h, hs⟩ := gstar_spec hP hσ0 hσ1 (fun s a => r s a + l * u s a)
  obtain ⟨W, hW, hWt⟩ := exists_kernel_total_le hP hσ0.le hs
  obtain ⟨s⟩ := ‹Nonempty S›
  have hQ : IsAdversary P σ (fun _ => W : Adversary S A) := fun _ s a => hW s a
  obtain ⟨C, hC0, hC⟩ := exists_abs_bound r
  obtain ⟨C', hC0', hC'⟩ := exists_abs_bound u
  have hr1 := Jfixed_le hπ r hW s
  have hu1 := mul_le_mul_of_nonneg_left (Jfixed_le hπ u hW s) hl
  refine le_trans (add_le_add hr1 hu1) (le_of_forall_pos_le_add fun ε hε => ?_)
  have hl1 : 0 < 1 + l := by linarith
  obtain ⟨δ, hδε⟩ : ∃ δ, δ = ε / (1 + l) := ⟨_, rfl⟩
  have hδ : 0 < δ := hδε ▸ div_pos hε hl1
  have h6 : δ + l * δ = ε := by rw [hδε]; field_simp
  obtain ⟨x, hx⟩ : ∃ x, x =
    liminf (fun n : ℕ => (1 / (n : ℝ)) * total r π (fun _ => W) n [] s) atTop := ⟨_, rfl⟩
  obtain ⟨y, hy⟩ : ∃ y, y =
    liminf (fun n : ℕ => (1 / (n : ℝ)) * total u π (fun _ => W) n [] s) atTop := ⟨_, rfl⟩
  have e1 : ∀ᶠ n : ℕ in atTop, x - δ < (1 / (n : ℝ)) * total r π (fun _ => W) n [] s :=
    eventually_lt_of_lt_liminf (hx ▸ sub_lt_self _ hδ)
      (isBoundedUnder_ge_of_abs (abs_avg_total_le hπ hQ hC0 hC s))
  have e2 : ∀ᶠ n : ℕ in atTop, y - δ < (1 / (n : ℝ)) * total u π (fun _ => W) n [] s :=
    eventually_lt_of_lt_liminf (hy ▸ sub_lt_self _ hδ)
      (isBoundedUnder_ge_of_abs (abs_avg_total_le hπ hQ hC0' hC' s))
  have e3 : ∀ᶠ n : ℕ in atTop, x - δ + l * (y - δ) ≤
      (1 / (n : ℝ)) * (n * gstar P σ (fun s a => r s a + l * u s a) -
        (-(h s - ⨅ t, h t)) - 0 * √(n : ℝ)) := by
    filter_upwards [e1, e2] with n h1 h2
    have h3 := hWt π hπ n [] s
    have h4 : (fun s a => r s a + l * u s a) = fun s a => 1 * r s a + l * u s a + 0 := by
      ext s a; ring
    have h5 := total_lin hπ hQ 1 l 0 r u n [] s
    rw [← h4] at h5
    calc x - δ + l * (y - δ)
        ≤ (1 / (n : ℝ)) * total r π (fun _ => W) n [] s
          + l * ((1 / (n : ℝ)) * total u π (fun _ => W) n [] s) :=
          add_le_add h1.le (mul_le_mul_of_nonneg_left h2.le hl)
      _ = (1 / (n : ℝ)) * total (fun s a => r s a + l * u s a) π (fun _ => W) n [] s := by
          rw [h5]; ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  have h5 := ge_of_tendsto (tendsto_lower _ _ 0) e3
  rw [← hx, ← hy]
  linarith

/-- **Nhận xét ở A.6: `OPT` không đổi nếu đối thủ yếu hơn.** Ngay cả khi đối thủ phải giữ một mô hình
cố định mãi mãi, cận trên đúng của phần thưởng dưới ràng buộc vẫn là `ρ⋆`. -/
theorem OPTfixed_eq_rhoStar (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hr : ∀ s a, 0 ≤ r s a ∧ r s a ≤ 1) (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1)
    (hτ : τ ≤ gstar P σ u) :
    IsLUB {x | ∃ π : Policy S A, IsPolicy π ∧ τ ≤ Jfixed P σ u π ∧ x = Jfixed P σ r π}
      (rhoStar P σ r u τ) := by
  constructor
  · rintro _ ⟨π, hπ, hu', rfl⟩
    refine le_rhoStar fun l hl => ?_
    have h1 := theorem10a_fixed hP hσ0 hσ1 r u hπ hl
    have h2 := mul_le_mul_of_nonneg_left hu' hl
    linarith
  · intro b hb
    refine (isLUB_rhoStar hP hσ0 hσ1 hr hu hτ).2 ?_
    rintro _ ⟨π, hπ, hu', rfl⟩
    exact (J_le_Jfixed hP hσ0.le hπ r).trans
      (hb ⟨π, hπ, hu'.trans (J_le_Jfixed hP hσ0.le hπ u), rfl⟩)

/-! ## Hai sự kiện để tính `ρ⋆` bằng lưới `λ` -/

/-- A.6(a): khi `ζ = g⋆_u - τ > 0` chỉ cần xét `λ ≤ 1/ζ`. -/
theorem rhoStar_eq_sInf_Icc (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hr : ∀ s a, 0 ≤ r s a ∧ r s a ≤ 1) (hζ : 0 < gstar P σ u - τ) :
    rhoStar P σ r u τ = sInf {x | ∃ l : ℝ, 0 ≤ l ∧ l ≤ 1 / (gstar P σ u - τ) ∧
      x = gstar P σ (fun s a => r s a + l * u s a) - l * τ} := by
  have hτ : τ ≤ gstar P σ u := by linarith
  have hr0 := fun s a => (hr s a).1
  have hbdd : BddBelow {x | ∃ l : ℝ, 0 ≤ l ∧ l ≤ 1 / (gstar P σ u - τ) ∧
      x = gstar P σ (fun s a => r s a + l * u s a) - l * τ} := by
    refine ⟨0, ?_⟩
    rintro _ ⟨l, hl, -, rfl⟩
    exact zero_le_dual hP hσ0 hσ1 hr0 hτ hl
  have h0 : gstar P σ (fun s a => r s a + 0 * u s a) - 0 * τ ≤ 1 := by
    have := gstar_le hP hσ0 hσ1 (c := fun s a => r s a + 0 * u s a) (M := 1)
      (fun s a => by linarith [(hr s a).2])
    linarith
  apply le_antisymm
  · refine le_csInf ⟨_, 0, le_rfl, by positivity, rfl⟩ ?_
    rintro _ ⟨l, hl, -, rfl⟩
    exact rhoStar_le hP hσ0 hσ1 hr0 hτ hl
  · refine le_rhoStar fun l hl => ?_
    rcases le_total l (1 / (gstar P σ u - τ)) with h | h
    · exact csInf_le hbdd ⟨l, hl, h, rfl⟩
    · refine (csInf_le hbdd ⟨0, le_rfl, by positivity, rfl⟩).trans (h0.trans ?_)
      have h1 := gstar_le_add hP hσ0 hσ1 (c := fun s a => l * u s a)
        (c' := fun s a => r s a + l * u s a) (e := 0) (fun s a => by linarith [hr0 s a])
      rw [gstar_const_mul hP hσ0 hσ1 u hl] at h1
      have h2 : 1 ≤ l * (gstar P σ u - τ) := by
        rwa [div_le_iff₀ hζ] at h
      linarith

/-- A.6(a): `λ ↦ g⋆_{r+λu}` có độ dốc trong `[0,1]`, nên với `τ ∈ [0,1]` hàm `g⋆_{r+λu} - λτ` là
1-Lipschitz: lưới `λ` cách đều `ε` cho `ρ⋆` với sai số không quá `ε`. -/
theorem dual_lipschitz (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) (hτ0 : 0 ≤ τ) (hτ1 : τ ≤ 1) {l l' : ℝ} (hll : l ≤ l') :
    0 ≤ gstar P σ (fun s a => r s a + l' * u s a) - gstar P σ (fun s a => r s a + l * u s a) ∧
    gstar P σ (fun s a => r s a + l' * u s a) - gstar P σ (fun s a => r s a + l * u s a) ≤
      l' - l ∧
    |(gstar P σ (fun s a => r s a + l' * u s a) - l' * τ) -
      (gstar P σ (fun s a => r s a + l * u s a) - l * τ)| ≤ l' - l := by
  have h1 := gstar_le_add hP hσ0 hσ1 (c := fun s a => r s a + l * u s a)
    (c' := fun s a => r s a + l' * u s a) (e := 0) (fun s a => by
      have := mul_le_mul_of_nonneg_right hll (hu s a).1
      linarith)
  have h2 := gstar_le_add hP hσ0 hσ1 (c := fun s a => r s a + l' * u s a)
    (c' := fun s a => r s a + l * u s a) (e := l' - l) (fun s a => by
      have := mul_le_mul_of_nonneg_left (hu s a).2 (sub_nonneg.mpr hll)
      linarith)
  have h3 : 0 ≤ (l' - l) * τ := mul_nonneg (sub_nonneg.mpr hll) hτ0
  have h4 : (l' - l) * τ ≤ (l' - l) * 1 := mul_le_mul_of_nonneg_left hτ1 (sub_nonneg.mpr hll)
  refine ⟨by linarith, by linarith, ?_⟩
  rw [abs_le]
  constructor <;> linarith

/-! ## Định lý 10(c), câu đầu -/

/-- **Định lý 10(c), theo kỳ vọng.** Sau `n ≥ 1` bước, trước mọi đối thủ, trung bình của `u` hụt so
với `τ` không quá `4 √((V + 1/σ)/n)`. -/
theorem theorem10c_expected (hP : IsKernel P) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    (hr : ∀ s a, 0 ≤ r s a ∧ r s a ≤ 1) (hu : ∀ s a, 0 ≤ u s a ∧ u s a ≤ 1) {V : ℝ} (hV : 0 < V)
    (hτ : τ ≤ gstar P σ u) {π : Policy S A} (hπ : IsDebtPolicy P σ r u V τ π)
    {Q : Adversary S A} (hQ : IsAdversary P σ Q) {n : ℕ} (hn : 0 < n) (s : S) :
    τ - (1 / (n : ℝ)) * total u π Q n [] s ≤ 4 * √((V + 1 / σ) / n) := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hσ' : 1 ≤ 1 / σ := by rw [le_div_iff₀ hσ0]; linarith
  have hτ1 : τ ≤ 1 := hτ.trans (gstar_le hP hσ0 hσ1 fun s a => (hu s a).2)
  rcases le_total (1 / σ) (n : ℝ) with h | h
  · have h1 := theorem10b_constraint_finite hP hσ0 hσ1 hr hu hV hτ hπ hQ n s
    obtain ⟨x, hx⟩ : ∃ x, x = 1 / σ := ⟨_, rfl⟩
    have h2 : 2 / σ = 2 * x := by rw [hx]; ring
    have h3 : 2 * V / σ = 2 * V * x := by rw [hx]; ring
    rw [h2, h3] at h1
    rw [← hx] at h1 h hσ' ⊢
    have hx0 : 0 ≤ x := by linarith
    -- `2x ≤ 2 √(n (V + x))` và `√(...) ≤ 2 √(n (V + x))`.
    have h4 : x ≤ √(n * (V + x)) := by
      refine Real.le_sqrt_of_sq_le ?_
      nlinarith [mul_le_mul_of_nonneg_right h hx0, mul_nonneg hn'.le hV.le]
    have h5 : √(n * (2 * (V + 1 / 2 + x)) + 2 * V * x) ≤ 2 * √(n * (V + x)) := by
      rw [Real.sqrt_le_left (by positivity), mul_pow, Real.sq_sqrt (by positivity)]
      nlinarith [mul_le_mul_of_nonneg_left h hV.le, mul_le_mul_of_nonneg_left hσ' hn'.le]
    have h6 : √((V + x) / n) = √(n * (V + x)) / n := by
      have h7 : (V + x) / n = n * (V + x) / n ^ 2 := by field_simp
      rw [h7, Real.sqrt_div (by positivity), Real.sqrt_sq hn'.le]
    rw [h6, one_div, inv_mul_eq_div, sub_le_iff_le_add, ← mul_div_assoc, ← add_div,
      le_div_iff₀ hn']
    linarith
  · have h1 : 0 ≤ total u π Q n [] s := by
      have := total_le hπ.isPolicy hQ (c := fun s a => (-1) * u s a + 0 * u s a + 0) (C := 0)
        (fun s a => by linarith [(hu s a).1]) n [] s
      rw [total_lin hπ.isPolicy hQ] at this
      linarith
    have h2 : 1 ≤ √((V + 1 / σ) / n) := by
      refine Real.le_sqrt_of_sq_le ?_
      rw [one_pow, le_div_iff₀ hn']
      linarith
    have h3 : 0 ≤ (1 / (n : ℝ)) * total u π Q n [] s := by positivity
    linarith

end RCAMDP
