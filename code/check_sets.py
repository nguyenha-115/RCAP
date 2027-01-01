"""Kiểm tra bằng số các công thức đúng (không có số dư) của Định lý 15 và 16, và bản sửa của Định lý 6 cho mọi A (Phụ lục A.4, A.10, A.11 của báo cáo).

  python3 check_sets.py               # vài phút
"""
import sys
from gadgets import *
rng = np.random.default_rng(20261228); bad = []


def report(name, value, ok, need):
    print(f"{'đạt ' if ok else 'SAI '} {name}: {value:.3g} (cần {need})", flush=True); bad.extend([] if ok else [name])


def cubic(n):
    """đồ thị bậc 3 ngẫu nhiên n đỉnh: nbr[i] là ba đỉnh kề của i"""
    while True:
        p = rng.permutation(np.repeat(np.arange(n), 3)).reshape(-1, 2); E = {tuple(sorted(x)) for x in p}
        if len(E) == 3 * n // 2 and all(a != b for a, b in E): return [[b if a == i else a for a, b in E if i in (a, b)] for i in range(n)]


def independent(nb):
    x = np.zeros(len(nb))
    for i in rng.permutation(len(nb)): x[i] = float(all(x[j] == 0 for j in nb[i]))
    return x


# ---------- Định lý 6 cho mọi A: tại m chỉ hành động 1 dùng trọng số q, các hành động khác dùng trọng số đều ----------
er = 0.
for _ in range(30):
    n = int(rng.choice([2, 6, 20])); A = int(rng.integers(2, 6)); sg = float(rng.choice([1 / 16, .05, .02])); q = gen.lb_q(gen.lb_theta(n, rng), rng.uniform(0, .5)); a, b = lb_instance(n, sg, q), lb_instance(n, sg, np.ones(n) / n); S = a[0].S; rows = []; r = np.zeros((S, A)); u = np.zeros((S, A))
    for s in range(S):
        for k in range(A): j = min(k, 1); rows.append((a if s != 0 or k == 1 else b)[0].rows[s * 2 + j]); r[s, k], u[s, k] = a[1][s, j], a[2][s, j]
    x = rng.random(n); z = rng.dirichlet(np.ones(A)); pi = np.full((S, A), 1 / A); pi[0] = z; pi[gen.LB0 + n:, 0] = 1 - x
    pi[gen.LB0 + n:, 1:] = x[:, None] / (A - 1); M = Model(S, A, rows); er = max(er, abs(M.ev(r, pi, sg)[0] - lb_gr(x.mean(), sg)), abs(M.ev(u, pi, sg)[0] - lb_gu(x.mean(), z[1] * (q @ x) + (1 - z[1]) * x.mean(), sg)))
report('Định lý 6 với A = 2 đến 5: g_r, g_u so với công thức', er, er < 1e-8, '0')


# ---------- Định lý 15: NP-khó với mỗi sigma <= 1/8 ----------
def Du(y, e, sg): return (.5 + y * (.25 + sg / 2) + sg * e / 6) / (2 - sg + sg * (1 - sg) * y)           # cận dưới của Dbar, e = e(x)/n
def Gu(y, e, sg): return (1 - sg) * (1 - (1 - sg) * Du(y, e, sg))


over = eq = gr = -9.
for n in (4, 6, 8, 10, 20, 50, 100):
    nb = GR['K4'] if n == 4 else cubic(n)
    for sg in (1 / 8, .1, .05, 1 / 64):
        M, r, u = hard_instance(nb, sg)
        for t in range(6):
            x = rng.random(n) if t < 2 else (rng.random(n) < rng.random()).astype(float) if t < 4 else independent(nb) * (1. if t == 4 else rng.random(n)); g = M.ev(u, hard_pi(x), sg)[0]; d_ = g - Gu(x.mean(), e_of(nb, x) / n, sg); over = max(over, d_); gr = max(gr, abs(M.ev(r, hard_pi(x), sg)[0] - hard_gr(x.mean(), sg)))
            if e_of(nb, x) == 0: eq = max(eq, abs(d_))
report('Định lý 15: g_r so với công thức', gr, gr < 1e-8, '0'); report('  g_u vượt cận trên G(xb, e/n)', over, over < 1e-9, '<= 0'); report('  lệch với cận khi tập được chọn độc lập', eq, eq < 1e-8, '0')


def window(lmin, lmax, F, f0):
    """trong khoảng (lmin, lmax), F = g_r + lam g_u lớn nhất đúng tại y = alpha/n và tăng theo alpha/n trên [1/4, 1/2]"""
    lam = (lmin + lmax) / 2; Y = np.linspace(0, 1, 2001); w = max(float((F(Y, np.maximum(Y - al, 0), lam) - F(al, 0., lam)).max()) for al in np.linspace(.25, .5, 26)); B = np.linspace(.25, .5, 101); return w, float(np.diff(F(B, 0., lam)).min() * 100), lam


wm = sl = -9.; sl = 9.
for sg in np.linspace(.001, .125, 60):
    k0 = .25 + sg / (2 * (2 - sg)); g = sg * (1 - sg) / (2 - sg); lmax = (1 + g / 4) / (4 * k0); lmin = (1 + g) / (4 * (k0 / (1 + g / 2) + sg / 6)); assert lmin < lmax, sg
    w, s, lam = window(lmin, lmax, lambda y, e, lam: hard_gr(y, sg) + lam * Gu(y, e, sg), None); wm = max(wm, w); sl = min(sl, s / sg)
report('  60 giá trị sigma trong (0; 1/8]: khoảng lambda không rỗng; max F - F(alpha/n)', wm, wm < 1e-12, '<= 0'); report('  độ dốc theo alpha/n, chia sigma', sl, sl > 0, 'dương')

top = cnt = -9; er = -9.
for n in (10, 12, 14):                                          # vét cạn mọi tập đỉnh: tập cho F lớn nhất phải là một tập độc lập lớn nhất của đồ thị
    for _ in range(2):
        nb = cubic(n); al = alpha(nb); B = np.array([[b >> i & 1 for i in range(n)] for b in range(1 << n)], float)
        for sg in (.1, 1 / 64):
            k0 = .25 + sg / (2 * (2 - sg)); g = sg * (1 - sg) / (2 - sg); lam = ((1 + g / 4) / (4 * k0) + (1 + g) / (4 * (k0 / (1 + g / 2) + sg / 6))) / 2; M, r, u = hard_instance(nb, sg)
            a, b = batch(M, r, u, np.stack([hard_pi(x) for x in B]), sg, 1e-12); F = a + lam * b; j = int(F.argmax()); er = max(er, abs(B[j].sum() - al) + e_of(nb, B[j])); top = max(top, float(F.max() - hard_gr(al / n, sg) - lam * Gu(al / n, 0., sg)))
report('  vét cạn 6 đồ thị 10 đến 14 đỉnh, sigma = 0,1 và 1/64: tập tốt nhất lệch với tập độc lập lớn nhất', er, er == 0, '0'); report('  max F trừ giá trị của công thức', abs(top), abs(top) < 1e-9, '0')


# ---------- Định lý 16: KL và chi bình phương ----------
def kl(q, p): return sum(a * np.log(a / b) if a > 0 else 0. for a, b in zip(q, p))
def wmin(p, h, kap, div):
    """min q.h với D(q || p) <= kap. KL: nghiêng mũ; chi bình phương: nghiệm tường minh trên phần giữ lại"""
    p, h = np.asarray(p, float), np.asarray(h, float)
    if np.ptp(h[p > 0]) < 1e-15: return float(p @ h)
    lo = p[h <= h[p > 0].min() + 1e-13].sum()
    if (-np.log(lo) if div == 'KL' else (1 - lo) / lo) <= kap: return float(h[p > 0].min())
    if div == 'KL':
        f = lambda b: (w := p * np.exp(-b * (h - h.min()))) / w.sum(); a, b = 0., 1.
        while kl(f(b), p) < kap: b *= 2
        for _ in range(100): m = (a + b) / 2; a, b = (m, b) if kl(f(m), p) < kap else (a, m)
        return float(f(a) @ h)
    A = p > 0
    while True:
        P = p[A].sum(); w = p[A] / P; m = w @ h[A]; v = w @ (h[A] - m)**2; q = w * (1 - (h[A] - m) * np.sqrt(max(P * (kap + 1) - 1, 0) / v))
        if q.min() >= -1e-12: return float(q @ h[A])
        i = np.nonzero(A)[0]; A[i[h[A] >= h[A].max() - 1e-13]] = False
def plus(p, kap, div):
    if div == 'chi2': return p + np.sqrt(kap * p * (1 - p))
    a, b = p, 1 - 1e-12
    for _ in range(200): m = (a + b) / 2; a, b = (m, b) if kl((m, 1 - m), (p, 1 - p)) < kap else (a, m)
    return a
def gain(rows, c, kap, div):
    """(gain, bias) bền vững; rows[s] = [(trọng số, nơi đến, xác suất, có bất định không)]. Lặp chính sách của đối thủ, lấy phân phối xấu nhất bằng đạo hàm số của wmin"""
    S = len(rows); h = rng.random(S) * 1e-6; g0 = 9
    for _ in range(60):
        W = np.zeros((S, S))
        for s in range(S):
            for w, i, p, un in rows[s]:
                if w <= 0: continue
                if un: e = 1e-7; b = wmin(p, h[i], kap, div); q = np.array([(wmin(p, h[i] + e * (np.arange(len(i)) == j), kap, div) - b) / e for j in range(len(i))]); q = np.maximum(q, 0); q /= q.sum()
                else: q = p
                np.add.at(W[s], i, w * q)
        x = np.linalg.solve(np.block([[np.eye(S) - W, np.ones((S, 1))], [np.eye(S)[:1], np.zeros((1, 1))]]), np.r_[c, 0.]); h, g = x[:S], x[S]
        if abs(g - g0) < 1e-12: break
        g0 = g
    T = np.array([c[s] + sum(w * (wmin(p, h[i], kap, div) if un else p @ h[i]) for w, i, p, un in rows[s] if w > 0) for s in range(S)]) - h; assert np.ptp(T) < 1e-6; return T.mean(), h
def Gk(y, e, pp): return 1 - (.5 + y * (.25 + pp / 2) + pp * e / 6) / (2 + pp * y)


for div, p in (('KL', .004), ('chi2', .001)):
    kap = .1; pp = plus(p, kap, div); er = ew = ee = -9.; dm = 9.; db = -9.; assert (-np.log(1 - p) if div == 'KL' else p / (1 - p)) <= kap
    for n in (4, 6, 8):
        nb = GR['K4'] if n == 4 else cubic(n)
        for t in range(4):
            x = rng.random(n) if t < 1 else (rng.random(n) < .6).astype(float) if t < 2 else independent(nb); one = np.ones(1)
            rows = [[(1., np.arange(1, n + 1), np.full(n, 1 / n), False)]] + [[(1 - x[i], np.array([0]), one, False), (x[i], np.r_[0, np.array(nb[i]) + 1], np.r_[1 - p, np.full(3, p / 3)], True)] for i in range(n)]
            er = max(er, abs(gain(rows, np.r_[0, .75 + x / 4], kap, div)[0] - (.75 + x.mean() / 4) / 2)); e = e_of(nb, x) / n; g, h = gain(rows, np.r_[1, .5 - x / 4], kap, div); d_ = g - Gk(x.mean(), e, pp); ew = max(ew, d_)
            dm = min(dm, float((h[0] - h[1:]).min()) - (1 - 2 * pp) / (4 * (2 - pp))); db = max(db, float((h[0] - h[1:]).mean()) - .75 / (2 - pp))
            if e == 0: ee = max(ee, abs(d_))
    report(f'Định lý 16(a), {div}, bán kính {kap}: g_r so với công thức', er, er < 1e-7, '0'); report('  g_u vượt cận trên', ew, ew < 1e-7, '<= 0'); report('  lệch với cận khi độc lập', ee, ee < 1e-7, '0'); report('  min D_j trừ cận dưới dương của nó', dm, dm > -1e-7, '>= 0'); report('  Dbar trừ cận trên của nó', db, db < 1e-7, '<= 0')
    p = .05; pp = plus(p, kap, div); er = 0.
    for n in (4, 10):
        for _ in range(3):
            q = rng.dirichlet(np.ones(n)); x = rng.random(n); be = rng.random(); m, a, o, z, z0 = range(n, n + 5); one = np.ones(1); un = np.full(n, 1 / n)      # be: xác suất chọn hành động 1 (hành động duy nhất dùng q) tại o
            rows = [[(x[j], np.array([z]), one, False), (1 - x[j], np.array([z0]), one, False)] for j in range(n)] + [[(1., np.array([o, a]), np.array([p, 1 - p]), True)], [(1., np.arange(n), un, False)], [(be, np.arange(n), q, False), (1 - be, np.arange(n), un, False)], [(1., np.array([m]), one, False)], [(1., np.array([m]), one, False)]]
            r = np.zeros(n + 5); u = np.zeros(n + 5); r[[o, z]] = 1; u[[a, z0]] = 1; er = max(er, abs(gain(rows, r, kap, div)[0] - x.mean() / 4), abs(gain(rows, u, kap, div)[0] - ((1 - pp) + 1 - pp * (be * (q @ x) + (1 - be) * x.mean()) - (1 - pp) * x.mean()) / 4))
    report(f'Định lý 16(b), {div}: g_r, g_u so với công thức', er, er < 1e-7, '0')
wm, sl = -9., 9.
for pp in np.linspace(.001, .05, 30):
    lmax = (2 + pp / 4) / (2 + 2 * pp); lmin = (2 + pp) / (8 * ((1 + pp) / (4 + pp) + pp / 6)); assert lmin < lmax, pp
    w, s, lam = window(lmin, lmax, lambda y, e, lam: (.75 + y / 4) / 2 + lam * Gk(y, e, pp), None); wm = max(wm, w); sl = min(sl, s / pp)
report('  30 giá trị p+ trong (0; 0,05]: khoảng lambda không rỗng; max F - F(alpha/n)', wm, wm < 1e-12, '<= 0'); report('  độ dốc theo alpha/n, chia p+', sl, sl > 0, 'dương')
print('TẤT CẢ ĐẠT' if not bad else f'CÓ {len(bad)} MỤC SAI: {bad}'); sys.exit(bool(bad))
