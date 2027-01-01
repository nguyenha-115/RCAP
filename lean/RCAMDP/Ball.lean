import RCAMDP.Defs
import Mathlib.Topology.Order.Compact
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Kịch bản xấu nhất trong quả cầu TV (đầu Phụ lục A.1)

Kết quả chính: `f_p(h) = σ · min h + φ_p(h)`, trong đó `φ_p(h)` là giá trị nhỏ nhất của `μᵀh` khi
`0 ≤ μ ≤ p` và `μ` có tổng `1 - σ`. Từ đó `φ_p` co với hệ số `1 - σ`.
-/

namespace RCAMDP

variable {S : Type*} [Fintype S]

/-! ## Cực tiểu đạt được, và các tính chất cơ bản -/

theorem mem_ball_self {σ : ℝ} (hσ : 0 ≤ σ) {p : S → ℝ} (hp : IsProb p) : p ∈ Ball σ p :=
  ⟨hp.1, hp.2, by simpa [tv] using hσ⟩

theorem isCompact_ball (σ : ℝ) (p : S → ℝ) : IsCompact (Ball σ p) := by
  have h1 : IsClosed {q : S → ℝ | ∀ t, 0 ≤ q t} := by
    have h : {q : S → ℝ | ∀ t, 0 ≤ q t} = ⋂ t, {q : S → ℝ | 0 ≤ q t} := by
      ext q; simp
    rw [h]
    exact isClosed_iInter fun t => isClosed_le continuous_const (continuous_apply t)
  have h2 : IsClosed {q : S → ℝ | ∑ t, q t = 1} :=
    isClosed_eq (continuous_finsetSum _ fun t _ => continuous_apply t) continuous_const
  have h3 : IsClosed {q : S → ℝ | tv q p ≤ σ} := by
    refine isClosed_le ?_ continuous_const
    unfold tv
    exact continuous_const.mul
      (continuous_finsetSum _ fun t _ => ((continuous_apply t).sub continuous_const).abs)
  have hcl : IsClosed (Ball σ p) := h1.inter (h2.inter h3)
  refine (isCompact_Icc (a := (0 : S → ℝ)) (b := 1)).of_isClosed_subset hcl ?_
  rintro q ⟨hq0, hqs, -⟩
  refine ⟨fun t => hq0 t, fun t => ?_⟩
  have := Finset.single_le_sum (f := q) (fun i _ => hq0 i) (Finset.mem_univ t)
  simpa [hqs] using this

/-- Cực tiểu trong `f_p(h)` luôn đạt được. -/
theorem exists_worst {σ : ℝ} (hσ : 0 ≤ σ) {p : S → ℝ} (hp : IsProb p) (h : S → ℝ) :
    ∃ q ∈ Ball σ p, ∑ t, q t * h t = worst σ p h := by
  have hcont : Continuous fun q : S → ℝ => ∑ t, q t * h t :=
    continuous_finsetSum _ fun t _ => (continuous_apply t).mul continuous_const
  have hne : ((fun q : S → ℝ => ∑ t, q t * h t) '' Ball σ p).Nonempty :=
    ⟨_, p, mem_ball_self hσ hp, rfl⟩
  exact ((isCompact_ball σ p).image hcont).sInf_mem hne

theorem worst_le {σ : ℝ} {p q : S → ℝ} (hq : q ∈ Ball σ p) (h : S → ℝ) :
    worst σ p h ≤ ∑ t, q t * h t := by
  have hcont : Continuous fun q : S → ℝ => ∑ t, q t * h t :=
    continuous_finsetSum _ fun t _ => (continuous_apply t).mul continuous_const
  exact csInf_le ((isCompact_ball σ p).image hcont).bddBelow ⟨q, hq, rfl⟩

theorem sum_add_const {X : Type*} [Fintype X] {q : X → ℝ} (hq : ∑ t, q t = 1) (h : X → ℝ) (k : ℝ) :
    ∑ t, q t * (h t + k) = ∑ t, q t * h t + k := by
  simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hq, one_mul]

theorem sum_le_sum_of_weight {X : Type*} [Fintype X] {q : X → ℝ} (hq : ∀ t, 0 ≤ q t) {f g : X → ℝ}
    (h : ∀ t, f t ≤ g t) : ∑ t, q t * f t ≤ ∑ t, q t * g t :=
  Finset.sum_le_sum fun t _ => mul_le_mul_of_nonneg_left (h t) (hq t)

theorem worst_mono {σ : ℝ} (hσ : 0 ≤ σ) {p : S → ℝ} (hp : IsProb p) {h h' : S → ℝ}
    (hh : ∀ t, h t ≤ h' t) : worst σ p h ≤ worst σ p h' := by
  obtain ⟨q, hq, hq'⟩ := exists_worst hσ hp h'
  rw [← hq']
  exact (worst_le hq h).trans (sum_le_sum_of_weight hq.1 hh)

/-- Cộng một hằng số vào `h` thì `f_p(h)` tăng đúng hằng số đó. -/
theorem worst_add_const {σ : ℝ} (hσ : 0 ≤ σ) {p : S → ℝ} (hp : IsProb p) (h : S → ℝ) (k : ℝ) :
    worst σ p (fun t => h t + k) = worst σ p h + k := by
  apply le_antisymm
  · obtain ⟨q, hq, hq'⟩ := exists_worst hσ hp h
    rw [← hq', ← sum_add_const hq.2.1]
    exact worst_le hq _
  · obtain ⟨q, hq, hq'⟩ := exists_worst hσ hp (fun t => h t + k)
    rw [← hq', sum_add_const hq.2.1]
    linarith [worst_le hq h]

theorem sum_const_mul {X : Type*} [Fintype X] (q h : X → ℝ) (k : ℝ) :
    ∑ t, q t * (k * h t) = k * ∑ t, q t * h t := by
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun t _ => by ring

theorem worst_const_mul {σ : ℝ} (hσ : 0 ≤ σ) {p : S → ℝ} (hp : IsProb p) (h : S → ℝ) {k : ℝ}
    (hk : 0 ≤ k) : worst σ p (fun t => k * h t) = k * worst σ p h := by
  apply le_antisymm
  · obtain ⟨q, hq, hq'⟩ := exists_worst hσ hp h
    rw [← hq', ← sum_const_mul]
    exact worst_le hq _
  · obtain ⟨q, hq, hq'⟩ := exists_worst hσ hp (fun t => k * h t)
    rw [← hq', sum_const_mul]
    exact mul_le_mul_of_nonneg_left (worst_le hq h) hk

/-- Tổng hai kịch bản xấu nhất riêng không vượt kịch bản xấu nhất của tổng. -/
theorem worst_add_le {σ : ℝ} (hσ : 0 ≤ σ) {p : S → ℝ} (hp : IsProb p) (h h' : S → ℝ) :
    worst σ p h + worst σ p h' ≤ worst σ p (fun t => h t + h' t) := by
  obtain ⟨q, hq, hq'⟩ := exists_worst hσ hp (fun t => h t + h' t)
  rw [← hq']
  simp only [mul_add, Finset.sum_add_distrib]
  exact add_le_add (worst_le hq h) (worst_le hq h')

/-! ## Tách `f_p(h) = σ · min h + φ_p(h)` -/

/-- Hai phân phối cách nhau không quá `σ` theo TV thì có chung một phần khối lượng đúng `1 - σ`. -/
theorem exists_overlap {σ : ℝ} (hσ1 : σ ≤ 1) {p q : S → ℝ} (hp : IsProb p) (hq : q ∈ Ball σ p) :
    ∃ μ : S → ℝ, (∀ t, 0 ≤ μ t) ∧ (∀ t, μ t ≤ p t) ∧ (∀ t, μ t ≤ q t) ∧ ∑ t, μ t = 1 - σ := by
  obtain ⟨hq0, hqs, htv⟩ := hq
  obtain ⟨hp0, hps⟩ := hp
  have hmin : ∀ t, min (p t) (q t) = (p t + q t - |q t - p t|) / 2 := by
    intro t
    rcases le_total (p t) (q t) with h | h
    · rw [min_eq_left h, abs_of_nonneg (by linarith)]; ring
    · rw [min_eq_right h, abs_of_nonpos (by linarith)]; ring
  obtain ⟨M, hMdef⟩ : ∃ M, M = ∑ t, min (p t) (q t) := ⟨_, rfl⟩
  have hM : M = 1 - tv q p := by
    rw [hMdef]
    simp only [hmin, tv]
    rw [← Finset.sum_div, Finset.sum_sub_distrib, Finset.sum_add_distrib, hps, hqs]
    ring
  have hM1 : 1 - σ ≤ M := by rw [hM]; linarith
  have h1 : 0 ≤ 1 - σ := by linarith
  have hM0 : 0 ≤ M := h1.trans hM1
  have hr0 : 0 ≤ (1 - σ) / M := div_nonneg h1 hM0
  have hr1 : (1 - σ) / M ≤ 1 := div_le_one_of_le₀ hM1 hM0
  have hm0 : ∀ t, 0 ≤ min (p t) (q t) := fun t => le_min (hp0 t) (hq0 t)
  refine ⟨fun t => (1 - σ) / M * min (p t) (q t), fun t => mul_nonneg hr0 (hm0 t),
    fun t => ?_, fun t => ?_, ?_⟩
  · exact (mul_le_of_le_one_left (hm0 t) hr1).trans (min_le_left _ _)
  · exact (mul_le_of_le_one_left (hm0 t) hr1).trans (min_le_right _ _)
  · rw [← Finset.mul_sum, ← hMdef]
    rcases eq_or_ne M 0 with h0 | h0
    · have h2 : 1 - σ = 0 := le_antisymm (by linarith) h1
      rw [h2]; simp
    · exact div_mul_cancel₀ _ h0

theorem ciInf_le' (h : S → ℝ) (t : S) : ⨅ t, h t ≤ h t :=
  ciInf_le (Set.finite_range h).bddBelow t

theorem le_ciSup' (h : S → ℝ) (t : S) : h t ≤ ⨆ t, h t :=
  le_ciSup (Set.finite_range h).bddAbove t

theorem worst_zero {σ : ℝ} (hσ : 0 ≤ σ) {p : S → ℝ} (hp : IsProb p) :
    worst σ p (fun _ => 0) = 0 := by
  have := worst_const_mul hσ hp (fun _ => (0 : ℝ)) le_rfl
  simpa using this

variable [Nonempty S]

/-- Chiều "≤": giữ lại `μ ≤ p` có khối lượng `1 - σ`, dồn `σ` vào trạng thái thấp nhất của `h`. -/
theorem worst_le_of_subprob {σ : ℝ} (hσ0 : 0 ≤ σ) {p : S → ℝ} (hp : IsProb p) (h : S → ℝ)
    {μ : S → ℝ} (hμ0 : ∀ t, 0 ≤ μ t) (hμp : ∀ t, μ t ≤ p t) (hμs : ∑ t, μ t = 1 - σ) :
    worst σ p h ≤ ∑ t, μ t * h t + σ * ⨅ t, h t := by
  classical
  obtain ⟨t₀, ht₀⟩ := exists_eq_ciInf_of_finite (f := h)
  let e : S → ℝ := fun t => if t = t₀ then σ else 0
  have he0 : ∀ t, 0 ≤ e t := fun t => by
    by_cases ht : t = t₀ <;> simp [e, ht, hσ0]
  have hes : ∑ t, e t = σ := by simp [e]
  have heh : ∑ t, e t * h t = σ * h t₀ := by simp [e, ite_mul]
  have hqmem : (fun t => μ t + e t) ∈ Ball σ p := by
    refine ⟨fun t => add_nonneg (hμ0 t) (he0 t), ?_, ?_⟩
    · rw [Finset.sum_add_distrib, hμs, hes]; ring
    · have hb : ∀ t, |μ t + e t - p t| ≤ (p t - μ t) + e t := fun t => by
        rw [abs_le]
        constructor <;> linarith [hμp t, he0 t]
      have hsum : ∑ t, |μ t + e t - p t| ≤ 2 * σ := by
        calc ∑ t, |μ t + e t - p t| ≤ ∑ t, ((p t - μ t) + e t) :=
              Finset.sum_le_sum fun t _ => hb t
          _ = 2 * σ := by
              rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, hp.2, hμs, hes]; ring
      unfold tv
      linarith
  have h1 := worst_le hqmem h
  have h2 : ∑ t, (μ t + e t) * h t = ∑ t, μ t * h t + σ * ⨅ t, h t := by
    simp only [add_mul, Finset.sum_add_distrib]
    rw [heh, ht₀]
  linarith

/-- Chiều "≥": mọi `q` trong quả cầu đều giữ lại ít nhất `1 - σ` khối lượng của `p`. -/
theorem exists_subprob_eq {σ : ℝ} (hσ0 : 0 ≤ σ) (hσ1 : σ ≤ 1) {p : S → ℝ} (hp : IsProb p)
    (h : S → ℝ) :
    ∃ μ : S → ℝ, (∀ t, 0 ≤ μ t) ∧ (∀ t, μ t ≤ p t) ∧ ∑ t, μ t = 1 - σ ∧
      ∑ t, μ t * h t + σ * ⨅ t, h t = worst σ p h := by
  obtain ⟨q, hq, hqh⟩ := exists_worst hσ0 hp h
  obtain ⟨μ, hμ0, hμp, hμq, hμs⟩ := exists_overlap hσ1 hp hq
  refine ⟨μ, hμ0, hμp, hμs, le_antisymm ?_ (worst_le_of_subprob hσ0 hp h hμ0 hμp hμs)⟩
  have h1 : ∑ t, (q t - μ t) * (⨅ t, h t) ≤ ∑ t, (q t - μ t) * h t :=
    Finset.sum_le_sum fun t _ =>
      mul_le_mul_of_nonneg_left (ciInf_le' h t) (by linarith [hμq t])
  have h2 : ∑ t, (q t - μ t) * h t = ∑ t, q t * h t - ∑ t, μ t * h t := by
    simp only [sub_mul, Finset.sum_sub_distrib]
  rw [← Finset.sum_mul, Finset.sum_sub_distrib, hq.2.1, hμs, h2, hqh] at h1
  linarith

/-- `φ_p(h) = f_p(h) - σ · min h`: phần còn lại sau khi tách lượng `σ` mà đối thủ dồn vào trạng thái
thấp nhất. -/
noncomputable def phi (σ : ℝ) (p h : S → ℝ) : ℝ := worst σ p h - σ * ⨅ t, h t

/-- Công thức đầu Phụ lục A.1:
`f_p(h) = σ · min h + min {μᵀh : 0 ≤ μ ≤ p, μ(S) = 1 - σ}`. -/
theorem worst_eq_min_add {σ : ℝ} (hσ0 : 0 ≤ σ) (hσ1 : σ ≤ 1) {p : S → ℝ} (hp : IsProb p)
    (h : S → ℝ) :
    worst σ p h = σ * (⨅ t, h t) + sInf ((fun μ : S → ℝ => ∑ t, μ t * h t) ''
      {μ | (∀ t, 0 ≤ μ t ∧ μ t ≤ p t) ∧ ∑ t, μ t = 1 - σ}) := by
  obtain ⟨μ, hμ0, hμp, hμs, hμ⟩ := exists_subprob_eq hσ0 hσ1 hp h
  have hlb : ∀ x ∈ (fun μ : S → ℝ => ∑ t, μ t * h t) ''
      {μ | (∀ t, 0 ≤ μ t ∧ μ t ≤ p t) ∧ ∑ t, μ t = 1 - σ},
      worst σ p h - σ * (⨅ t, h t) ≤ x := by
    rintro _ ⟨ν, ⟨hν, hνs⟩, rfl⟩
    have := worst_le_of_subprob hσ0 hp h (fun t => (hν t).1) (fun t => (hν t).2) hνs
    simp only
    linarith
  have hmem : ∑ t, μ t * h t ∈ (fun μ : S → ℝ => ∑ t, μ t * h t) ''
      {μ | (∀ t, 0 ≤ μ t ∧ μ t ≤ p t) ∧ ∑ t, μ t = 1 - σ} :=
    ⟨μ, ⟨fun t => ⟨hμ0 t, hμp t⟩, hμs⟩, rfl⟩
  have h1 := csInf_le ⟨_, hlb⟩ hmem
  have h2 := le_csInf ⟨_, hmem⟩ hlb
  linarith

/-- Tính co của `φ_p`: nếu `h ≤ h' + d` thì `φ_p(h) ≤ φ_p(h') + (1 - σ) d` (Phụ lục A.1(a)). -/
theorem phi_le_add {σ : ℝ} (hσ0 : 0 ≤ σ) (hσ1 : σ ≤ 1) {p : S → ℝ} (hp : IsProb p)
    {h h' : S → ℝ} {d : ℝ} (hd : ∀ t, h t ≤ h' t + d) :
    phi σ p h ≤ phi σ p h' + (1 - σ) * d := by
  obtain ⟨μ, hμ0, hμp, hμs, hμ⟩ := exists_subprob_eq hσ0 hσ1 hp h'
  have h1 := worst_le_of_subprob hσ0 hp h hμ0 hμp hμs
  have h2 : ∑ t, μ t * h t ≤ ∑ t, μ t * h' t + (1 - σ) * d := by
    calc ∑ t, μ t * h t ≤ ∑ t, μ t * (h' t + d) := sum_le_sum_of_weight hμ0 hd
      _ = ∑ t, μ t * h' t + (1 - σ) * d := by
          rw [← hμs]; simp only [mul_add, Finset.sum_add_distrib, Finset.sum_mul]
  unfold phi
  linarith

theorem phi_zero {σ : ℝ} (hσ : 0 ≤ σ) {p : S → ℝ} (hp : IsProb p) :
    phi σ p (fun _ => 0) = 0 := by
  unfold phi
  rw [worst_zero hσ hp]
  simp

end RCAMDP
