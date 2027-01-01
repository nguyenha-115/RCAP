# Kiểm tra bằng máy các định lý cốt lõi (Lean 4 + mathlib)

Thư mục này chứa chứng minh hình thức của Bổ đề 1, Định lý 10, Mệnh đề 11(a) và Mệnh đề 17(a)-(b)
trong báo cáo. Lean kiểm tra từng bước suy luận; người đọc chỉ cần tự kiểm tra rằng **định nghĩa và phát
biểu** khớp với báo cáo. Muốn vậy, đọc `RCAMDP/Defs.lean` rồi `RCAMDP/Main.lean` là đủ cho các mục
chính; Mệnh đề 17 nằm ở `RCAMDP/Prop17.lean`.

## Bảng đối chiếu

| Tên trong Lean | Mục trong báo cáo | Nội dung |
|---|---|---|
| `bo_de_1` | Bổ đề 1 (D.1, A.1) | Co theo độ trải với hệ số `1-σ`; nghiệm Bellman tồn tại và duy nhất; `sp(h) ≤ 1/σ`; phép lặp hội tụ; `J_c(π;s) = g` với mọi `s` |
| `bo_de_1_toi_uu`, `A6a_second` | (A.6a) | Như trên cho toán tử tối ưu; `sp(h) ≤ rng(c)/σ`; hiệu hai bias có độ trải `≤ rng(c-c')/σ` |
| `dinh_ly_10a_can_tren` | 10(a), chiều cận trên | `J_r + λ J_u ≤ g⋆_{r+λu}` với mọi chính sách có nhớ |
| `dinh_ly_10` | Định lý 10 (a), (b), và phần kỳ vọng của (c) | `OPT = ρ⋆`; chính sách nợ có `J_u ≥ τ`, `J_r ≥ OPT - (1/V)(½+1/σ)`; mức hụt `≤ 4√((V+1/σ)/n)` |
| `dinh_ly_10b_huu_han`, `A6c` | (A.6c) và hai cận hữu hạn bước | Hằng số tường minh |
| `menh_de_11a` | Mệnh đề 11(a) (6.7, A.7) | Cả trường hợp không dư (`κ = 0`) và có dư (`κ > 0`) |
| `prop17a` | Mệnh đề 17(a) | Cận trên cho phần còn thua tối ưu |
| `prop17b`, `prop17b_bias` | Mệnh đề 17(b) | Hai cách hiểu "chung một mô hình xấu nhất" (xem dưới) |
| `OPTfixed_eq_rhoStar` | Nhận xét ở A.6 | `OPT` không đổi khi đối thủ phải giữ một mô hình cố định |
| `rhoStar_eq_sInf_Icc`, `dual_lipschitz` | A.6(a) | Chỉ cần `λ ≤ 1/ζ`; hàm đối ngẫu 1-Lipschitz theo `λ` |
| `worst_eq_min_add`, `worstTotal_markov`, `J_eq_iInf_Jat` | A.1, mục 4 | Các công thức dùng trong định nghĩa |

## Giả thiết

- `S`, `A` hữu hạn, khác rỗng; mỗi hàng `P(s,a)` là một phân phối; `0 < σ ≤ 1`.
- Tập bất định TV theo từng cặp `(s,a)`. Đối thủ thấy toàn bộ lịch sử, trạng thái và hành động hiện tại.
- Định lý 10: `r, u ∈ [0,1]`, `V > 0`, có chính sách dừng đạt `g_u^π ≥ τ`. Riêng `dinh_ly_10a_can_tren`
  không cần tính khả thi và không cần `r, u ∈ [0,1]`.
- Mệnh đề 11(a): `u ∈ [0,1]`, `B ≥ 1`, và `g_u ≥ τ` (hoặc `≥ τ + κ`) cho chính sách dự phòng.
- Không giả thiết `τ ≥ 0`, trừ `dual_lipschitz` (cần `τ ∈ [0,1]`).

Không dùng giả thiết nào khác. Mọi định lý chỉ dựa trên ba tiên đề chuẩn `propext`, `Classical.choice`,
`Quot.sound`; xem `kiem_tra.txt`.

## Chỗ viết khác báo cáo

- `J` đặt `min` theo trạng thái đầu bên trong `liminf`; `J_eq_iInf_Jat` chứng minh nó bằng `min_s J_c(π;s)`.
- Kỳ vọng là tổng hữu hạn tính lùi theo lịch sử, không dùng lý thuyết độ đo.
- Chính sách nợ: ở **mọi** trạng thái, chỉ chơi hành động đạt cực đại trong phương trình Bellman với bias
  tối ưu của `V r + Y u`. Một chính sách chỉ có gain tối ưu thì chưa đủ cho chứng minh này.
- 10(c): báo cáo chỉ nói "cỡ"; ở đây hằng số là 4.
- 17(b): `prop17b` hiểu là một mô hình `W` mà dưới nó trung bình dài hạn của `r` và `u` cùng bằng giá trị
  xấu nhất; `prop17b_bias` hiểu là `W` đạt cực tiểu của cả hai bias ở mọi hàng.

## Những gì KHÔNG được kiểm tra

- Mọi khẳng định về thời gian đa thức và NP-khó.
- Câu "trên hầu như mọi lần chạy" ở 10(c).
- Mệnh đề 11(b), 17(c); Định lý 12 (học từ mẫu) và các định lý khác của báo cáo.
- Các biến thể ở A.6: lưới nợ có làm tròn ngẫu nhiên, sàn nợ, trần trọng số. Vì vậy chứng minh nói về
  chính sách nợ lý tưởng, không nói về bản làm tròn trong mã nguồn.
- Mã Python/C và các số liệu thực nghiệm.

## Cách dựng lại

Cần `elan`. Phiên bản Lean và mathlib đã ghim trong `lean-toolchain` và `lake-manifest.json`. Trong một bản
sao của thư mục này:

```
lake exe cache get          # tải mathlib dựng sẵn, không biên dịch lại
lake build
lake env lean KiemTra.lean  # in phát biểu và tiên đề
```
