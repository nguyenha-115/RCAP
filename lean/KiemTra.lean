import RCAMDP

/-!
In các tiên đề mà mỗi định lý chính dùng tới. Kết quả đúng chỉ gồm `propext`, `Classical.choice`,
`Quot.sound` (ba tiên đề chuẩn của Lean/mathlib); nếu còn chỗ bỏ trống thì sẽ hiện `sorryAx`.
Chạy: `lake env lean KiemTra.lean`
-/

open RCAMDP

#check @bo_de_1
#check @bo_de_1_toi_uu
#check @dinh_ly_10a_can_tren
#check @dinh_ly_10
#check @dinh_ly_10b_huu_han
#check @menh_de_11a
#check @prop17a
#check @prop17b
#check @prop17b_bias

#print axioms bo_de_1
#print axioms bo_de_1_toi_uu
#print axioms dinh_ly_10a_can_tren
#print axioms dinh_ly_10
#print axioms dinh_ly_10b_huu_han
#print axioms menh_de_11a
#print axioms prop17a
#print axioms prop17b
#print axioms prop17b_bias
#print axioms OPTfixed_eq_rhoStar
#print axioms J_eq_iInf_Jat
#print axioms exists_worst
#print axioms worst_eq_min_add
#print axioms exists_worstTotal
#print axioms worstTotal_markov
#print axioms total_eq_sum_expect
#print axioms A6a_second
#print axioms A6c
#print axioms feasible_iff
#print axioms gstar_isGreatest
#print axioms rhoStar_eq_sInf_Icc
#print axioms dual_lipschitz
