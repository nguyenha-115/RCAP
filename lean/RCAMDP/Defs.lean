import Mathlib.Topology.Algebra.Order.LiminfLimsup
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-!
# Định nghĩa (mục 4, 6.1 và 6.7 của báo cáo)

Đây là tệp duy nhất phải đọc kỹ để biết các định lý nói về cái gì. Mọi thứ đều hữu hạn: `S` là tập
trạng thái, `A` là tập hành động, một phân phối trên `S` là một hàm `S → ℝ` không âm có tổng bằng 1.
Kỳ vọng được viết bằng tổng hữu hạn, tính lùi từng bước, không dùng lý thuyết độ đo.
-/

open Filter Topology

namespace RCAMDP

variable {S A : Type*} [Fintype S] [Fintype A]

/-! ## Tập bất định TV -/

/-- `IsProb p`: `p` là một phân phối xác suất trên tập hữu hạn `X`. -/
def IsProb {X : Type*} [Fintype X] (p : X → ℝ) : Prop :=
  (∀ x, 0 ≤ p x) ∧ ∑ x, p x = 1

/-- Mô hình danh nghĩa hợp lệ: mỗi hàng `P s a` là một phân phối xác suất. -/
def IsKernel (P : S → A → S → ℝ) : Prop := ∀ s a, IsProb (P s a)

/-- Khoảng cách biến phân toàn phần `TV(p,q) = ½ ∑ₜ |p t - q t|` (mục 3 của báo cáo). -/
noncomputable def tv (p q : S → ℝ) : ℝ := (1 / 2) * ∑ t, |p t - q t|

/-- Quả cầu TV: mọi phân phối `q` trên `S` với `TV(q, p) ≤ σ`. Tích của các quả cầu này theo
`(s,a)` chính là tập bất định `𝒰_σ(P)` ở mục 4. -/
def Ball (σ : ℝ) (p : S → ℝ) : Set (S → ℝ) :=
  {q | (∀ t, 0 ≤ q t) ∧ ∑ t, q t = 1 ∧ tv q p ≤ σ}

/-- `worst σ p h = min {qᵀh : TV(q,p) ≤ σ}`, viết là `f_p(h)` ở Phụ lục A.1. Định nghĩa bằng cận
dưới đúng; `exists_worst` chứng minh rằng nó luôn đạt được. -/
noncomputable def worst (σ : ℝ) (p h : S → ℝ) : ℝ :=
  sInf ((fun q : S → ℝ => ∑ t, q t * h t) '' Ball σ p)

/-! ## Chính sách, đối thủ và giá trị dài hạn xấu nhất -/

/-- Lịch sử trước thời điểm hiện tại: danh sách các cặp (trạng thái, hành động), cũ nhất đứng đầu. -/
abbrev Hist (S A : Type*) := List (S × A)

/-- Chính sách bất kỳ (lớp `Π_H`): xác suất chọn hành động phụ thuộc toàn bộ lịch sử và trạng thái
hiện tại. -/
abbrev Policy (S A : Type*) := Hist S A → S → A → ℝ

/-- Đối thủ: thấy toàn bộ lịch sử, trạng thái và hành động hiện tại, rồi chọn phân phối của trạng
thái kế tiếp. -/
abbrev Adversary (S A : Type*) := Hist S A → S → A → S → ℝ

/-- Chính sách hợp lệ: ở mỗi lịch sử và trạng thái là một phân phối trên `A`. -/
def IsPolicy (π : Policy S A) : Prop := ∀ hist s, IsProb (π hist s)

/-- Đối thủ hợp lệ: ở mỗi bước, hàng được chọn nằm trong quả cầu TV quanh hàng danh nghĩa. -/
def IsAdversary (P : S → A → S → ℝ) (σ : ℝ) (Q : Adversary S A) : Prop :=
  ∀ hist s a, Q hist s a ∈ Ball σ (P s a)

/-- Tổng kỳ vọng của `c` trong `n` bước tới, khi đã có lịch sử `hist` và đang ở trạng thái `s`:
`𝔼[∑_{t<n} c(s_t,a_t)]` khi chính sách là `π` và đối thủ là `Q`. -/
noncomputable def total (c : S → A → ℝ) (π : Policy S A) (Q : Adversary S A) :
    ℕ → Hist S A → S → ℝ
  | 0, _, _ => 0
  | n + 1, hist, s =>
      ∑ a, π hist s a * (c s a + ∑ t, Q hist s a t * total c π Q n (hist ++ [(s, a)]) t)

/-- Kỳ vọng sau `n` bước tới của một đại lượng `f` phụ thuộc lịch sử và trạng thái lúc đó. -/
noncomputable def expect (π : Policy S A) (Q : Adversary S A) (f : Hist S A → S → ℝ) :
    ℕ → Hist S A → S → ℝ
  | 0, hist, s => f hist s
  | n + 1, hist, s =>
      ∑ a, π hist s a * ∑ t, Q hist s a t * expect π Q f n (hist ++ [(s, a)]) t

/-- Tổng `n` bước trong kịch bản xấu nhất, xuất phát từ `s`: cận dưới đúng theo mọi đối thủ có nhớ.
(`exists_worstTotal` chứng minh rằng nó đạt được.) -/
noncomputable def worstTotal (P : S → A → S → ℝ) (σ : ℝ) (c : S → A → ℝ) (π : Policy S A)
    (n : ℕ) (s : S) : ℝ :=
  ⨅ Q : {Q : Adversary S A // IsAdversary P σ Q}, total c π Q.1 n [] s

/-- `J_c(π; s)` ở mục 4: `liminf` của trung bình `n` bước xấu nhất, xuất phát từ `s`. -/
noncomputable def Jat (P : S → A → S → ℝ) (σ : ℝ) (c : S → A → ℝ) (π : Policy S A) (s : S) : ℝ :=
  liminf (fun n : ℕ => (1 / (n : ℝ)) * worstTotal P σ c π n s) atTop

/-- Giá trị dài hạn xấu nhất theo cả trạng thái đầu. `J_eq_iInf_Jat` chứng minh nó đúng bằng
`min_s J_c(π; s)`, đại lượng dùng trong bài toán RCAMDP ở mục 4. -/
noncomputable def J (P : S → A → S → ℝ) (σ : ℝ) (c : S → A → ℝ) (π : Policy S A) : ℝ :=
  liminf (fun n : ℕ => (1 / (n : ℝ)) * ⨅ s, worstTotal P σ c π n s) atTop

/-- Chính sách dừng (có thể ngẫu nhiên) hợp lệ: `w s a` là xác suất chọn `a` ở `s`. -/
def IsStationary (w : S → A → ℝ) : Prop := ∀ s, IsProb (w s)

/-- Chính sách dừng `w`, coi như một chính sách có nhớ nhưng không dùng tới lịch sử. -/
def stat (w : S → A → ℝ) : Policy S A := fun _ s a => w s a

/-! ## Toán tử Bellman bền vững, gain và bias -/

/-- Toán tử Bellman bền vững `𝓛_c^π` của chính sách dừng `w` (mục 4). -/
noncomputable def LPi (P : S → A → S → ℝ) (σ : ℝ) (c w : S → A → ℝ) (h : S → ℝ) (s : S) : ℝ :=
  ∑ a, w s a * (c s a + worst σ (P s a) h)

/-- Toán tử Bellman bền vững tối ưu: thay trung bình theo chính sách bằng `max` theo hành động
(Phụ lục A.6). -/
noncomputable def LOpt (P : S → A → S → ℝ) (σ : ℝ) (c : S → A → ℝ) (h : S → ℝ) (s : S) : ℝ :=
  ⨆ a, (c s a + worst σ (P s a) h)

/-- Độ trải `sp(h) = max h - min h`. -/
noncomputable def sp (h : S → ℝ) : ℝ := (⨆ s, h s) - ⨅ s, h s

/-- `rng(c) = max c - min c` (Phụ lục A.6). -/
noncomputable def rng (c : S → A → ℝ) : ℝ :=
  (⨆ x : S × A, c x.1 x.2) - ⨅ x : S × A, c x.1 x.2

/-- `(g, h)` thỏa phương trình Bellman của chính sách dừng `w`: `g + h = 𝓛_c^w h`. -/
def IsSolPi (P : S → A → S → ℝ) (σ : ℝ) (c w : S → A → ℝ) (g : ℝ) (h : S → ℝ) : Prop :=
  ∀ s, g + h s = LPi P σ c w h s

/-- `(g, h)` thỏa phương trình Bellman tối ưu: `g + h(s) = max_a [c(s,a) + f_{P_{sa}}(h)]`. -/
def IsSolOpt (P : S → A → S → ℝ) (σ : ℝ) (c : S → A → ℝ) (g : ℝ) (h : S → ℝ) : Prop :=
  ∀ s, g + h s = LOpt P σ c h s

/-- Gain bền vững `g_c^π` của chính sách dừng `w`: số `g` duy nhất mà phương trình Bellman của `w`
có nghiệm (tồn tại và duy nhất: `lemma1b_exists`, `lemma1b_unique`). -/
noncomputable def gainPi (P : S → A → S → ℝ) (σ : ℝ) (c w : S → A → ℝ) : ℝ :=
  Classical.epsilon fun g => ∃ h, IsSolPi P σ c w g h

/-- Gain bền vững tối ưu `g⋆_c`: số `g` duy nhất mà phương trình Bellman tối ưu có nghiệm
(tồn tại và duy nhất: `lemma1b_opt_exists`, `lemma1b_opt_unique`). -/
noncomputable def gstar (P : S → A → S → ℝ) (σ : ℝ) (c : S → A → ℝ) : ℝ :=
  Classical.epsilon fun g => ∃ h, IsSolOpt P σ c g h

/-! ## Bài toán có ràng buộc và chính sách nợ an toàn -/

/-- `ρ⋆ = inf_{λ ≥ 0} { g⋆_{r+λu} - λτ }` (Định lý 10). -/
noncomputable def rhoStar (P : S → A → S → ℝ) (σ : ℝ) (r u : S → A → ℝ) (τ : ℝ) : ℝ :=
  sInf {x | ∃ l : ℝ, 0 ≤ l ∧ x = gstar P σ (fun s a => r s a + l * u s a) - l * τ}

/-- Tập các giá trị phần thưởng đạt được bởi những chính sách giữ được ràng buộc, trong lớp rộng
nhất `Π_H`. -/
def feasibleValues (P : S → A → S → ℝ) (σ : ℝ) (r u : S → A → ℝ) (τ : ℝ) : Set ℝ :=
  {x | ∃ π : Policy S A, IsPolicy π ∧ τ ≤ J P σ u π ∧ x = J P σ r π}

/-- `OPT_{Π_H}(τ)`: phần thưởng tốt nhất của mọi chính sách (kể cả có nhớ) thỏa ràng buộc. -/
noncomputable def OPT (P : S → A → S → ℝ) (σ : ℝ) (r u : S → A → ℝ) (τ : ℝ) : ℝ :=
  sSup (feasibleValues P σ r u τ)

/-- Nợ an toàn sau một lịch sử: `Y₀ = 0`, `Y_{t+1} = max {0, Y_t + τ - u(s_t,a_t)}` (mục 6.7). -/
noncomputable def debt (τ : ℝ) (u : S → A → ℝ) (hist : Hist S A) : ℝ :=
  hist.foldl (fun y x => max 0 (y + τ - u x.1 x.2)) 0

/-- Phần thưởng gộp `V r + Y u`. -/
def mix (V Y : ℝ) (r u : S → A → ℝ) : S → A → ℝ := fun s a => V * r s a + Y * u s a

/-- Chính sách nợ an toàn (mục 6.7): khi nợ là `Y`, mọi hành động được chơi với xác suất khác 0 đều
đạt cực đại `(V r + Y u)(s,a) + f_{P_{sa}}(h)`, với `h` là một bias tối ưu của phần thưởng gộp
`V r + Y u`. Khi có nhiều hành động cùng đạt cực đại thì chọn thế nào cũng được, kể cả ngẫu nhiên. -/
structure IsDebtPolicy (P : S → A → S → ℝ) (σ : ℝ) (r u : S → A → ℝ) (V τ : ℝ)
    (π : Policy S A) : Prop where
  isPolicy : IsPolicy π
  greedy : ∀ hist s a, π hist s a ≠ 0 →
    ∃ g h, IsSolOpt P σ (mix V (debt τ u hist) r u) g h ∧
      ∀ b, mix V (debt τ u hist) r u s b + worst σ (P s b) h ≤
        mix V (debt τ u hist) r u s a + worst σ (P s a) h

end RCAMDP
