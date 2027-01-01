"""RNPG (Ganguly và cs., NeurIPS 2025, arXiv 2505.19238), cài lại từ mô tả trong bài, không dùng mã của tác giả.

Bản gốc: chiết khấu, chi phí nhỏ hơn ngưỡng, tập bất định KL. Ở đây đổi sang tập TV như phần còn lại của dự án:
c0 = 1 - r, c1 = 1 - u, b = (1 - tau)/(1 - gamma). Các tham số bài báo ghi rõ (gamma, lambda) được giữ nguyên.
Trả về một chính sách; khi chấm điểm vẫn dùng gain trung bình dài hạn bền vững như mọi phương pháp khác.
"""
from rc import *
L.rnpg.argtypes = [C.c_int, C.c_int, I, I, D, D, D, d, d, d, d, d, d, C.c_int, D, D]; L.rnpg.restype = d


def run_rnpg(M, R, U, sigma, tau, alpha, gamma=.99, lam=50., xi=0., T=1000, th0=None):
    """một lần chạy Algorithm 1; trả về (giá trị hàm thay thế, chính sách)"""
    th = np.zeros((M.S, M.A)) if th0 is None else np.array(th0, float); pi = np.zeros((M.S, M.A))
    v = L.rnpg(M.S, M.A, M.ptr, M.idx.copy(), M.p.copy(), np.ascontiguousarray(R, float).ravel(), np.ascontiguousarray(U, float).ravel(), sigma, tau, gamma, lam, xi, alpha, T, th, pi)
    return v, pi


GAMMA, LAM, ALPHAS, INITS = .999, 50., (.1, 1., 10., 100., 1000.), 4


def rnpg(M, R, U, sigma, tau, safe=False, seed=0, T=1000):
    """RNPG đã dò tham số: 5 bước học x 4 điểm khởi đầu (đều, và 3 lần softmax của N(0,1)) x 1000 vòng, tổng số vòng lặp ngang RCAP;
    giữ lần chạy có hàm thay thế nhỏ nhất trên mô hình M. gamma = 0,999 thay cho 0,99 để gần bài trung bình dài hạn hơn.
    safe=False: xi = 0 (Định lý 6.1); safe=True: xi = 2H/lambda (quan hệ trong Định lý 4.1), tức siết tau thêm 2/lambda = 0,04."""
    xi = 2 / (1 - GAMMA) / LAM if safe else 0.; rng = np.random.default_rng(seed); th = [np.zeros((M.S, M.A))] + [rng.standard_normal((M.S, M.A)) for _ in range(INITS - 1)]
    return min((run_rnpg(M, R, U, sigma, tau, a, GAMMA, LAM, xi, T, t) for t in th for a in ALPHAS), key=lambda x: x[0])[1]
