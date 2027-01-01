"""Primal-Only Actor Critic (Satheesh và cs., arXiv 2511.05758), Thuật toán 1, cài lại từ mô tả trong bài, không dùng mã của tác giả.

F(pi) = max{(1 - g_r)/lambda, tau - g_u + xi}. Mỗi vòng: tìm thành phần đang quyết định F, cập nhật
pi_{t+1}(.|s) = argmin_p eta <Q(s,.), p> + ||p - pi_t(.|s)||^2 với Q bền vững của thành phần đó; trả về chính sách có F nhỏ nhất.
Khác bản gốc ở một điểm có lợi cho họ: critic (Thuật toán 2 và 3 của bài) được thay bằng giá trị đúng trên mô hình đang có, nên không có sai số ước lượng.
"""
from rc import *
L.pocac.argtypes = [C.c_int, C.c_int, I, I, D, D, D, d, d, d, d, d, d, C.c_int, D, D]; L.pocac.restype = d


def run_poc(M, R, U, sigma, tau, eta, lam=50., xi=0., T=1000, pi0=None, scaled=False):
    """một lần chạy Thuật toán 1; trả về (F nhỏ nhất, chính sách)"""
    pi = np.full((M.S, M.A), 1 / M.A) if pi0 is None else np.array(pi0, float); best = np.zeros((M.S, M.A))
    v = L.pocac(M.S, M.A, M.ptr, M.idx.copy(), M.p.copy(), np.ascontiguousarray(R, float).ravel(), np.ascontiguousarray(U, float).ravel(), sigma, tau, lam, xi, eta / lam if scaled else eta, eta, T, pi, best)
    return v, best


# (bước học, có chia bước của phần thưởng cho lambda hay không). Bài không nói rõ điểm thứ hai nên thử cả hai cách đọc; 5 cấu hình này tốt nhất trong 10 cấu hình đã thử khi biết đúng P.
STEPS, INITS = ((1., True), (10., True), (1e-2, False), (1e-1, False), (1., False)), 4


def poc(M, R, U, sigma, tau, safe=False, seed=0, lam=50., T=1000):
    """bản đã dò tham số, cùng khuôn và cùng ngân sách với RNPG trong rnpg.py: 5 bước học x 4 điểm khởi đầu x 1000 vòng, giữ lần chạy có F nhỏ nhất trên mô hình M.
    lambda = 4/max(eps, zeta) theo Bổ đề 6 của bài; 50 ứng với eps = 0,08. safe = True siết ngưỡng thêm xi = 2/lambda, cùng mức với RNPG an toàn."""
    rng = np.random.default_rng(seed); th = [np.zeros((M.S, M.A))] + [rng.standard_normal((M.S, M.A)) for _ in range(INITS - 1)]
    p0 = [np.exp(t) / np.exp(t).sum(1, keepdims=True) for t in th]
    return min((run_poc(M, R, U, sigma, tau, e, lam, 2 / lam if safe else 0., T, p, sc) for p in p0 for e, sc in STEPS), key=lambda x: x[0])[1]
