"""Kiểm tra bằng số từng bước chứng minh của Định lý 10, 12, 14 và Mệnh đề 11 trên bài toán ngẫu nhiên (Phụ lục A.6 đến A.9 của báo cáo).

  python3 check_memory.py [seed]      # hai đến ba phút; mỗi dòng in giá trị xấu nhất gặp được và điều kiện phải thỏa
"""
import sys
from memory import *
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; rng = np.random.default_rng([20261228, seed]); bad = []


def report(name, value, ok, need):
    print(f"{'đạt ' if ok else 'SAI '} {name}: {value:.3g} (cần {need})", flush=True); bad.extend([] if ok else [name])


def random_mdp(Smax=8, Amax=4):
    S, A = int(rng.integers(3, Smax + 1)), int(rng.integers(2, Amax + 1)); P = rng.dirichlet(np.ones(S) * rng.choice([.1, .5, 1.]), (S, A)); R, U = rng.random((2, S, A)); return P, dense(P), R, U


def table(y, act, tau, U, start=0):
    """bộ điều khiển tùy ý trên lưới nợ y: act[k, s]"""
    c = object.__new__(Debt); c.y = np.asarray(y, float); c.act = np.ascontiguousarray(act, dtype=np.int32); t = np.clip(c.y[:, None] + tau - U[np.arange(U.shape[0])[None], c.act], 0, c.y[-1])
    j = np.clip(np.searchsorted(c.y, t, 'right') - 1, 0, len(y) - 2); c.nx = j + (t - c.y[j]) / (c.y[j + 1] - c.y[j]); c.start = start; return c


def Fmin(M, h, sg, skip=None, y=0.):
    """min_q q.h theo từng hàng; hàng skip (nếu có) được thay bằng min h + y"""
    S, A = M.S, M.A; q = np.zeros((S, A)); mn = h.min()
    for k, (i, p) in enumerate(M.rows):
        i = np.asarray(i); p = np.asarray(p, float); rem = sg; v = 0.
        for e in np.argsort(-h[i]): m = min(rem, p[e]); rem -= m; v += (p[e] - m) * h[i[e]]
        q[k // A, k % A] = v + (sg - rem) * mn
    if skip is not None: q[skip] = mn + y
    return q


def adversary(p, sg):
    """một phân phối ngẫu nhiên trong hình cầu TV bán kính sg quanh p"""
    w = p.copy(); rem = sg * rng.random()
    for j in rng.permutation(len(p)): m = min(rem, w[j]); w[j] -= m; rem -= m
    w[rng.integers(len(p))] += 1 - w.sum(); return w


# ---------- Định lý 10: biết đúng mô hình ----------
lo_u = lo_r = hi_r = -9.; n10 = 0
for _ in range(15):
    P, M, R, U = random_mdp(); sg = float(rng.choice([.05, .1, .3])); u_max = solve(M, U, sg)[0]; tau = u_max * float(rng.uniform(.5, .97)); V = float(rng.choice([30., 100., 300.]))
    c = Debt(M, R, U, tau, sg, V, fine=1.); r, u = worst(M, R, c), worst(M, U, c); n10 += 1
    lo_u = max(lo_u, tau - u[0]); lo_r = max(lo_r, c.opt - (.5 + 1 / sg) / V - r[0]); hi_r = max(hi_r, r[1] - c.opt)
    for _ in range(4):                                         # không chính sách có nhớ nào vượt cận trên khi vẫn giữ ràng buộc
        K = 12; k = table(np.arange(K), rng.integers(0, M.A, (K, M.S)), tau, U); a, b = worst(M, R, k, sg), worst(M, U, k, sg); lam = rng.exponential(3.); hi_r = max(hi_r, a[1] + lam * b[1] - solve(M, R + lam * U, sg)[0] - 1e-7)
report(f'Định lý 10, {n10} bài: tau - J_u', lo_u, lo_u < 1e-6, '<= 0'); report('  OPT_H - (1/2+1/sigma)/V - J_r', lo_r, lo_r < 1e-7, '<= 0'); report('  J_r (hoặc J_r + lam J_u) vượt cận trên của mọi chính sách', hi_r, hi_r < 1e-6, '<= 0')


# ---------- Định lý 10: nợ trung bình dài hạn khi biên Slater dương ----------
def average_debt(P, U, act, y, tau, sg):
    """cận trên của nợ trung bình dài hạn lớn nhất mà đối thủ thấy cả trạng thái lẫn số nợ ép được; các mức nợ y cách nhau 1"""
    K, S = act.shape; n = np.arange(S); t = np.clip(y[:, None] + tau - U[n[None], act], 0, y[-1]); j = np.clip(t.astype(int), 0, K - 2); f = (t - j)[:, :, None]; Q = P[n[None], act]; h = np.zeros((K, S)); top = np.inf
    for _ in range(20000):
        v = (1 - f) * h[j] + f * h[j + 1]; o = np.argsort(v, 2); q = np.take_along_axis(Q, o, 2); v = np.take_along_axis(v, o, 2); cut = np.clip(sg - (np.cumsum(q, 2) - q), 0, q)      # dời sg từ giá trị nhỏ sang giá trị lớn nhất
        k = y[:, None] + ((q - cut) * v).sum(2) + cut.sum(2) * v[:, :, -1]; e = k - h; h = k - k.min(); top = min(top, float(e.max()))
        if np.ptp(e) < 1e-2 * top: break
    return top


debt = -9.; n_ = 0
while n_ < 8:
    P, M, R, U = random_mdp(4, 3); sg = float(rng.choice([.2, .4])); V = float(rng.choice([1., 2., 4.])); zeta = float(rng.uniform(.15, .3)); tau = solve(M, U, sg)[0] - zeta
    if tau <= 0: continue
    n_ += 1; bound = (V + .5 + 1 / sg) / zeta; y = np.arange(int(3 * bound) + 1.); act = np.array([solve(M, V * R + q * U, sg)[2] for q in y]); debt = max(debt, average_debt(P, U, act, y, tau, sg) / bound)
report(f'  nợ trung bình dài hạn chia cho cận ở A.6, {n_} bài', debt, debt <= 1, '<= 1')

# ---------- Mệnh đề 11(a): dưới mức B chơi bừa, từ mức B chơi an toàn ----------
w_ok = w_bad = -np.inf; n11 = rough = 0
for _ in range(60):
    P, M, R, U = random_mdp(6, 3); sg = float(rng.choice([.05, .1, .3])); pi = solve(M, U, sg)[2]; g = M.ev(U, np.eye(M.A)[pi], sg)[0]; B = int(rng.integers(1, 30)); K = B + 400; act = rng.integers(0, M.A, (K, M.S)); act[B:] = pi; y = np.arange(K)
    if rng.random() < .5: act[:B] = solve(M, -U, sg)[2]           # chơi có hại nhất cho ràng buộc
    for kap, good in ((.03, True), (-.03, False)):
        t_ = g - kap; q = worst(M, U, table(y, act, t_, U), sg); v = t_ - q[q[1] - q[0] > 1e-6]     # hệ có nhiều lớp hồi quy thì worst chỉ chính xác tới 1e-4: so với đầu trên của khoảng
        if good: w_ok = max(w_ok, v); n11 += 1; rough += q[1] - q[0] > 1e-6
        else: w_bad = max(w_bad, v)
report(f'Mệnh đề 11(a), {n11} bài ({rough} bài chấm tới 1e-4), dự phòng dư 0,03: tau - J_u', w_ok, w_ok < 1e-6, '<= 0'); report('  đối chứng, dự phòng hụt 0,03: hụt nhiều nhất', w_bad, w_bad > .02, 'dương, để biết phép thử có thể thất bại')

# ---------- Mệnh đề 11(b): lưới có hai chế độ, tự do (F) và trả nợ (T). Bất đẳng thức một bước với thế năng tường minh, kể cả chi phí chuyển chế độ ----------
mode = -9.; n11 = 0
while n11 < 40:
    P, M, R, U = random_mdp(5, 3); sg = float(rng.choice([.1, .3])); V = float(rng.choice([5., 20., 100.])); ps = solve(M, U, sg)[2]; tau = float(rng.uniform(.1, .9)); gs, hs = M.ev(U, np.eye(M.A)[ps], sg); kap = gs - tau; n = np.arange(M.S)
    if kap < .03: continue
    n11 += 1; hs = hs - hs.min(); B = max(2., 2 * V / kap) * float(rng.uniform(1, 2)); rho = optimum(M, R, U, tau, sg, 30, 6)[0]; C1, C2 = (V + B) / sg, (B / 2 + 1) / sg; Cb = (C1 + C2) / 2
    def bias(y): _g, h, a = solve(M, V * R + y * U, sg, tol=1e-11 * (V + y)); return h - h.min(), a
    def pot(y, m): return (bias(y)[0] - y * y / 2 - Cb * np.clip(2 * y / B - 1, 0, 1)) if m == 'F' else (y * hs - y * y / 2 - Cb * np.clip(2 - 2 * y / B, 0, 1) + (C1 - C2) / 2)
    for m in 'FT':
        for y in np.r_[rng.uniform(0, B, 4), B - rng.random(), 0.] if m == 'F' else np.r_[rng.uniform(B / 2, 2 * B, 4), B / 2 + rng.random()]:
            a = bias(y)[1] if m == 'F' else ps; now = pot(y, m)
            for s in n:
                y1 = max(0., y + tau - U[s, a[s]]); m1 = 'T' if (y1 >= B if m == 'F' else y1 > B / 2) else 'F'; i, p = M.rows[s * M.A + a[s]]
                H = pot(y1, m1); q = np.asarray(p, float).copy(); rem = sg
                for e in np.argsort(-H[i]): t = min(rem, q[e]); q[e] -= t; rem -= t
                mode = max(mode, (V * (rho - R[s, a[s]]) + now[s] - (q @ H[i] + (sg - rem) * H.min()) - .5 - 1 / sg - (C1 + C2) / B) / V)
report(f'Mệnh đề 11(b), {n11} bài: phần vượt của bất đẳng thức một bước', mode, mode < 1e-6, '<= 0')

# ---------- Định lý 12: các bước của chứng minh học từ mẫu ----------
mx = dict.fromkeys(('span', 'lip', 'loo', 'loo_lip', 'var', 'step', 'pot'), -np.inf)
for _ in range(60):
    P, M, R, U = random_mdp(); S, A = M.S, M.A; sg = float(rng.choice([.05, .1, .3])); N = int(rng.choice([300, 1000, 10000])); E = M.sample(N, rng); x = rng.random(); C_ = (1 - x) * R + x * U
    a1, b1, a2, b2 = rng.exponential(size=4); h1, h2 = solve(E, a1 * R + b1 * U, sg)[1], solve(E, a2 * R + b2 * U, sg)[1]; mx['span'] = max(mx['span'], np.ptp(h1) * sg / (a1 + b1)); mx['lip'] = max(mx['lip'], np.ptp(h1 - h2) * sg / (abs(a1 - a2) + abs(b1 - b2)))
    g, h, a = solve(E, C_, sg, tol=1e-12); h = h - h.min(); s0, a0 = int(rng.integers(S)), int(rng.integers(A)); y = Fmin(E, h, sg)[s0, a0]
    def replaced(y):                                           # bài toán đã thay hàng (s0, a0) bằng "min h + y"
        k = np.zeros(S)
        for _ in range(int(40 / sg)): T = (C_ + Fmin(E, k, sg, (s0, a0), y)).max(1); k = T - T.min()
        return k
    k = replaced(y); dy = rng.random() * (1 - sg) / sg; mx['loo'] = max(mx['loo'], np.abs(k - h).max()); mx['loo_lip'] = max(mx['loo_lip'], np.ptp(replaced(dy) - k) * sg / max(abs(dy - y), 1e-9))
    e = np.abs(Fmin(E, h, sg) - Fmin(M, h, sg))[np.arange(S), a]; p = P[np.arange(S), a]; var = p @ h**2 - (p @ h)**2
    # L nhỏ nhất để e <= sqrt(2 L Var / N) + L/(sigma N) ở mọi trạng thái: nghiệm của phương trình bậc hai theo sqrt(L)
    q2, q1 = 1 / (sg * N), np.sqrt(2 * var / N); L_ = max(float((((-q1 + np.sqrt(q1**2 + 4 * q2 * e)) / (2 * q2))**2).max()), 1e-9)
    if N >= 8 / 3 * L_ / sg:
        th = np.sqrt(sg * L_ / (6 * N)); vt = th / (1 - 2 * th / sg); eps0 = 4 * np.sqrt(3 * L_ / (2 * sg * N)) + 2 * L_ / (sg * N); H = h + vt * h**2
        for s in range(S):
            for _ in range(10):
                w = adversary(P[s, a[s]], sg); mx['var'] = max(mx['var'], var[s] - (w @ h**2 - h[s]**2 + (3 + 2 * e[s]) / sg)); mx['step'] = max(mx['step'], g - eps0 + H[s] - (C_[s, a[s]] + w @ H))
    V = float(rng.choice([10., 100.])); f1 = rng.exponential(V); f2 = max(0., f1 + rng.uniform(-1, 1)); vt = sg / 2 * rng.random(); G = []
    for f in (f1, f2): t = solve(E, V * R + f * U, sg, tol=1e-12 * (V + f))[1]; t = t - t.min(); G.append(t + vt * t**2 / (V + f))
    mx['pot'] = max(mx['pot'], np.abs(G[0] - G[1]).max() * sg / max(abs(f1 - f2), 1e-9))
report('Định lý 12: sigma sp(h)', mx['span'], mx['span'] <= 1 + 1e-9, '<= 1'); report('  Lipschitz của bias theo phần thưởng, nhân sigma', mx['lip'], mx['lip'] <= 1 + 1e-6, '<= 1'); report('  thay một hàng: lệch với nghiệm gốc', mx['loo'], mx['loo'] < 1e-6, '0')
report('  thay một hàng: Lipschitz theo y, nhân sigma', mx['loo_lip'], mx['loo_lip'] <= 1 + 1e-5, '<= 1'); report('  phương sai dưới mọi đối thủ', mx['var'], mx['var'] < 1e-9, '<= 0'); report('  bất đẳng thức một bước với thế năng V + theta V^2', mx['step'], mx['step'] < 1e-9, '<= 0'); report('  thế năng đổi khi nợ đổi 1 đơn vị, nhân sigma', mx['pot'], mx['pot'] <= 2.5, '<= 2,5')


# ---------- Định lý 14: họ bài toán "trạng thái trung tâm" ----------
def hub(n, A, q, sg, D, good, strict=False, zp=.2):
    """trạng thái 0 là trung tâm b, trạng thái 1..n là x_i; good[i] là hành động đúng ở x_i"""
    S = n + 1; rows = []; R = np.zeros((S, A)); U = np.zeros((S, A)); rows += [(np.arange(S), np.r_[1 - q - sg, np.full(n, (q + sg) / n)])] * A
    for i in range(n):
        for a in range(A):
            e = q * (1 - D) if a == good[i] or (strict and a == 0) else q * (1 + D); rows.append((np.array([0, i + 1]), np.array([e, 1 - e]))); R[i + 1, a], U[i + 1, a] = ((1., 1 - 2 * zp) if a == 0 else (0., 1.)) if strict else (1., 0.)
    return Model(S, A, rows), R, U


gs = up = sp_ = fb = o_ = ups = kl = -9.; n14 = 0
for _ in range(40):
    n = int(rng.integers(2, 7)); A = int(rng.integers(2, 5)); sg = float(rng.choice([.02, .05, .1])); q = float(rng.uniform(sg, .125)); D = float(rng.uniform(.01, .1)); good = rng.integers(0, A, n)
    X, X_ = 1 / (sg + q * (1 - D)), 1 / (sg + q * (1 + D)); g0 = X / (X + 1 / q); v = X_ / (X + 1 / q); M, R, U = hub(n, A, q, sg, D, good); gs = max(gs, abs(solve(M, R, sg)[0] - g0)); a, b = q * (1 + D), q * (1 - D); kl = max(kl, (a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))) / (q * D * D)); n14 += 1
    for _ in range(12):
        pi = rng.dirichlet(np.full(A, rng.choice([.1, 1., 5.])), n + 1); r, h = M.ev(R, pi, sg); W = 1 - np.mean(pi[np.arange(1, n + 1), good]); up = max(up, r - (g0 - 2 * D * g0 * v * W)); sp_ = max(sp_, np.ptp(h) * q * (1 - D))
    A = int(rng.integers(3, 6)); good = rng.integers(1, A, n); zp = float(rng.uniform(.02, .4)); D = float(rng.uniform(.005, .05)); X, X_ = 1 / (sg + q * (1 - D)), 1 / (sg + q * (1 + D)); M, R, U = hub(n, A, q, sg, D, good, True, zp); k0 = X / (X + 1 / q); v = X_ / (X + 1 / q); tau = k0 * (1 - zp); z = k0 * zp; opt = optimum(M, R, U, tau, sg)[0]
    half = np.zeros((n + 1, A)); half[:, 0] = .5; half[np.arange(1, n + 1), good] = .5; half[0] = 1 / A; o_ = max(o_, abs(solve(M, U, sg)[0] - tau - z), abs(M.ev(R, half, sg)[0] - k0 / 2), tau - M.ev(U, half, sg)[0], opt - k0 / 2 - 1e-4)
    for _ in range(12):                                        # hai bất đẳng thức tuyến tính, đúng cho mọi chính sách kể cả không khả thi (nhờ vậy đúng cho lịch luân phiên)
        pi = rng.dirichlet(np.full(A, rng.choice([.01, .1, 1., 5.])), n + 1); (r, h1), (u, h2) = M.ev(R, pi, sg), M.ev(U, pi, sg); sp_ = max(sp_, np.ptp(h1) * q * (1 - D), np.ptp(h2) * q * (1 - D)); W = np.mean(1 - pi[np.arange(1, n + 1), good] - pi[1:, 0])
        ups = max(ups, 2 * zp * r + u - (k0 - 2 * D * k0 * v * W)); fb = max(fb, u - (k0 - 2 * zp * v * pi[1:, 0].mean()))
report(f'Định lý 14(a), {n14} bài: g* so với công thức', gs, gs < 1e-8, '0'); report('  J_r vượt cận g* - 2 Delta g* v W', up, up < 1e-9, '<= 0'); report('  độ trải của mọi chính sách, nhân q(1-Delta)', sp_, sp_ <= 1 + 1e-9, '<= 1'); report('  KL của một mẫu, chia q Delta^2', kl, kl <= 5.01, '<= 5,01')
report('Định lý 14(b): zeta, OPT so với công thức', o_, o_ < 1e-6, '0'); report('  2 zeta\' J_r + J_u vượt cận ở (A.9b)', ups, ups < 1e-9, '<= 0'); report('  J_u vượt cận ở (A.9b)', fb, fb < 1e-9, '<= 0')
print('TẤT CẢ ĐẠT' if not bad else f'CÓ {len(bad)} MỤC SAI: {bad}'); sys.exit(bool(bad))
